(function () {
  'use strict';

  var DEFAULT_API_BASE = 'http://localhost:5000';
  var DEFAULT_DISCLAIMER = 'Este resultado é apoio à triagem e não substitui avaliação médica.';
  var PREDICT_TIMEOUT_MS = 15000;
  var MODEL_INFO_TIMEOUT_MS = 6000;

  var FIELD_CONFIG = [
    { name: 'age', label: 'Idade', unit: 'anos', min: 10, max: 70, step: 1 },
    { name: 'systolic_bp', label: 'Pressão sistólica', unit: 'mmHg', min: 60, max: 200, step: 1 },
    { name: 'diastolic_bp', label: 'Pressão diastólica', unit: 'mmHg', min: 40, max: 140, step: 1 },
    { name: 'blood_sugar', label: 'Glicemia', unit: 'mmol/L', min: 1, max: 30, step: 0.1 },
    { name: 'body_temp', label: 'Temperatura corporal', unit: '°F', min: 90, max: 110, step: 0.1 },
    { name: 'heart_rate', label: 'Frequência cardíaca', unit: 'bpm', min: 30, max: 180, step: 1 }
  ];

  var METRIC_LABELS = {
    accuracy: 'Acurácia',
    balanced_accuracy: 'Acurácia balanceada',
    f1: 'F1',
    recall_high_risk: 'Recall (risco elevado)',
    roc_auc: 'ROC AUC'
  };

  var percentFormatter = new Intl.NumberFormat('pt-BR', {
    style: 'percent',
    maximumFractionDigits: 1
  });

  var numberFormatter = new Intl.NumberFormat('pt-BR', {
    maximumFractionDigits: 2
  });

  var form = document.getElementById('risk-form');

  if (!form) {
    return;
  }

  var apiBase = resolveApiBase();
  var inputs = {};
  var fieldErrors = {};
  var fieldErrorTexts = {};

  FIELD_CONFIG.forEach(function (config) {
    var input = document.getElementById(config.name);
    var error = document.getElementById(config.name + '-error');

    if (!input || !error) {
      return;
    }

    inputs[config.name] = input;
    fieldErrors[config.name] = error;
    fieldErrorTexts[config.name] = error.querySelector('.field-error-text');
  });

  var errorSummary = document.getElementById('error-summary');
  var errorSummaryList = document.getElementById('error-summary-list');
  var requestError = document.getElementById('request-error');
  var requestErrorTitle = document.getElementById('request-error-title');
  var requestErrorText = document.getElementById('request-error-text');
  var submitButton = document.getElementById('submit-button');
  var submitLabel = document.getElementById('submit-label');
  var submitSpinner = document.getElementById('submit-spinner');
  var resetButton = document.getElementById('reset-button');
  var resultRegion = document.getElementById('result-region');
  var resultStale = document.getElementById('result-stale');
  var resultTitle = document.getElementById('result-title');
  var modelStatus = document.getElementById('model-status');
  var modelStatusText = document.getElementById('model-status-text');
  var modelMeta = document.getElementById('model-meta');
  var modelMetrics = document.getElementById('model-metrics');
  var modelNote = document.getElementById('model-note');
  var modelRetry = document.getElementById('model-retry');
  var apiBaseValue = document.getElementById('api-base-value');

  var currentErrors = new Map();
  var formAttempted = false;
  var hasResult = false;
  var modelInfoLoading = false;

  if (!submitButton || !resultRegion || !errorSummary) {
    return;
  }

  apiBaseValue.textContent = apiBase;

  form.addEventListener('submit', handleSubmit);
  form.addEventListener('input', handleInput);
  resetButton.addEventListener('click', handleReset);
  modelRetry.addEventListener('click', loadModelInfo);

  loadModelInfo();

  /* API base */

  function resolveApiBase() {
    var params = new URLSearchParams(window.location.search);
    var candidates = [params.get('api'), window.MVP_API_BASE];

    for (var i = 0; i < candidates.length; i += 1) {
      var normalized = normalizeApiBase(candidates[i]);

      if (normalized) {
        return normalized;
      }
    }

    return DEFAULT_API_BASE;
  }

  function normalizeApiBase(value) {
    if (typeof value !== 'string' || value.trim() === '') {
      return null;
    }

    try {
      var url = new URL(value.trim());

      if (url.protocol !== 'http:' && url.protocol !== 'https:') {
        return null;
      }

      if (url.username || url.password) {
        return null;
      }

      url.search = '';
      url.hash = '';

      return url.href.replace(/\/+$/, '');
    } catch (error) {
      return null;
    }
  }

  /* Validation */

  function validateForm() {
    clearAllFieldErrors();

    FIELD_CONFIG.forEach(function (config) {
      var message = validateField(config);

      if (message) {
        setFieldError(config.name, message);
      }
    });

    return new Map(currentErrors);
  }

  function validateField(config) {
    var input = inputs[config.name];

    if (!input) {
      return null;
    }

    var raw = input.value.trim();

    if (input.validity && input.validity.badInput) {
      return config.label + ' deve ser um número válido.';
    }

    if (raw === '') {
      return 'Informe um valor para ' + config.label + '.';
    }

    var value = toNumber(raw.replace(',', '.'));

    if (!Number.isFinite(value)) {
      return config.label + ' deve ser um número válido.';
    }

    if (value < config.min || value > config.max) {
      return config.label + ' deve estar entre ' + numberFormatter.format(config.min) + ' e ' +
        numberFormatter.format(config.max) + ' ' + config.unit + '.';
    }

    var decimals = decimalPlaces(config.step);
    var factor = Math.pow(10, decimals);

    if (Math.abs(value * factor - Math.round(value * factor)) > 1e-9) {
      if (decimals === 0) {
        return config.label + ' deve ser um número inteiro.';
      }

      return config.label + ' deve ter no máximo ' + decimals + ' casa decimal.';
    }

    return null;
  }

  function decimalPlaces(value) {
    var text = String(value);
    var dot = text.indexOf('.');

    return dot === -1 ? 0 : text.length - dot - 1;
  }

  function toNumber(value) {
    if (value === null || value === undefined || value === '' || typeof value === 'boolean') {
      return Number.NaN;
    }

    var number = Number(value);

    return Number.isFinite(number) ? number : Number.NaN;
  }

  function setFieldError(name, message) {
    var input = inputs[name];
    var error = fieldErrors[name];
    var text = fieldErrorTexts[name];

    currentErrors.set(name, message);

    if (input) {
      input.setAttribute('aria-invalid', 'true');
    }

    if (text) {
      text.textContent = message;
    }

    if (error) {
      error.hidden = false;
    }
  }

  function clearFieldError(name) {
    var input = inputs[name];
    var error = fieldErrors[name];
    var text = fieldErrorTexts[name];

    currentErrors.delete(name);

    if (input) {
      input.removeAttribute('aria-invalid');
    }

    if (text) {
      text.textContent = '';
    }

    if (error) {
      error.hidden = true;
    }
  }

  function clearAllFieldErrors() {
    FIELD_CONFIG.forEach(function (config) {
      clearFieldError(config.name);
    });
  }

  function updateErrorSummary(options) {
    var focusSummary = Boolean(options && options.focus);

    if (currentErrors.size === 0) {
      errorSummary.hidden = true;
      errorSummaryList.replaceChildren();
      return;
    }

    var items = [];

    FIELD_CONFIG.forEach(function (config) {
      if (!currentErrors.has(config.name)) {
        return;
      }

      var item = document.createElement('li');
      var link = document.createElement('a');

      link.href = '#' + config.name;
      link.textContent = config.label + ': ' + currentErrors.get(config.name);
      link.addEventListener('click', function (event) {
        event.preventDefault();

        if (inputs[config.name]) {
          inputs[config.name].focus();
        }
      });

      item.appendChild(link);
      items.push(item);
    });

    errorSummaryList.replaceChildren.apply(errorSummaryList, items);
    errorSummary.hidden = false;

    if (focusSummary) {
      errorSummary.focus();
    }
  }

  function handleInput(event) {
    var input = event.target;

    if (!(input instanceof HTMLInputElement)) {
      return;
    }

    var config = null;

    FIELD_CONFIG.forEach(function (candidate) {
      if (candidate.name === input.name) {
        config = candidate;
      }
    });

    if (!config) {
      return;
    }

    if (hasResult) {
      resultStale.hidden = false;
    }

    if (!formAttempted) {
      return;
    }

    var message = validateField(config);

    if (message) {
      setFieldError(config.name, message);
    } else {
      clearFieldError(config.name);
    }

    updateErrorSummary();
  }

  /* Submit flow */

  async function handleSubmit(event) {
    event.preventDefault();

    if (submitButton.disabled) {
      return;
    }

    formAttempted = true;
    hideRequestError();

    var errors = validateForm();

    if (errors.size > 0) {
      updateErrorSummary({ focus: true });
      resultStale.hidden = true;
      renderResultError('Revise os dados destacados e selecione “Calcular risco” novamente.');
      return;
    }

    updateErrorSummary();
    setLoading(true);
    resultStale.hidden = true;
    renderResultLoading();

    try {
      var data = await requestJson('/predict', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Accept': 'application/json'
        },
        body: JSON.stringify(readPayload())
      }, PREDICT_TIMEOUT_MS);

      var prediction = normalizePrediction(data);

      if (!prediction) {
        throw new ApiError('invalid', 'A resposta da API não contém os dados esperados.');
      }

      renderResult(prediction);
      hasResult = true;

      if (modelStatus.classList.contains('status--offline')) {
        loadModelInfo();
      }
    } catch (error) {
      handlePredictError(error);
    } finally {
      setLoading(false);
    }
  }

  function readPayload() {
    var payload = {};

    FIELD_CONFIG.forEach(function (config) {
      var input = inputs[config.name];
      var raw = input ? input.value.trim().replace(',', '.') : '';

      payload[config.name] = Number(raw);
    });

    return payload;
  }

  function setLoading(isLoading) {
    submitButton.disabled = isLoading;
    submitButton.setAttribute('aria-busy', isLoading ? 'true' : 'false');
    submitLabel.textContent = isLoading ? 'Calculando...' : 'Calcular risco';
    submitSpinner.hidden = !isLoading;
    resetButton.disabled = isLoading;
    form.setAttribute('aria-busy', isLoading ? 'true' : 'false');
    resultRegion.setAttribute('aria-busy', isLoading ? 'true' : 'false');

    FIELD_CONFIG.forEach(function (config) {
      if (inputs[config.name]) {
        inputs[config.name].disabled = isLoading;
      }
    });
  }

  function handleReset() {
    form.reset();
    formAttempted = false;
    hasResult = false;
    clearAllFieldErrors();
    updateErrorSummary();
    hideRequestError();
    resultStale.hidden = true;
    renderResultEmpty();

    if (inputs.age) {
      inputs.age.focus();
    }
  }

  /* API */

  function ApiError(kind, message, options) {
    this.name = 'ApiError';
    this.kind = kind;
    this.message = message;
    this.status = options && options.status ? options.status : null;
    this.payload = options && options.payload ? options.payload : null;
  }

  ApiError.prototype = Object.create(Error.prototype);
  ApiError.prototype.constructor = ApiError;

  async function requestJson(path, options, timeoutMs) {
    var controller = new AbortController();
    var timeoutId = window.setTimeout(function () {
      controller.abort();
    }, timeoutMs);

    try {
      var response;

      try {
        response = await fetch(apiBase + path, Object.assign({}, options, {
          signal: controller.signal,
          credentials: 'omit',
          mode: 'cors',
          cache: 'no-store',
          referrerPolicy: 'no-referrer'
        }));
      } catch (error) {
        if (error && error.name === 'AbortError') {
          throw new ApiError('timeout', 'Tempo de resposta excedido.');
        }

        throw new ApiError('network', 'Falha de conexão.');
      }

      var payload = null;
      var contentType = response.headers.get('content-type') || '';

      if (contentType.indexOf('application/json') !== -1) {
        try {
          payload = await response.json();
        } catch (error) {
          if (error && error.name === 'AbortError') {
            throw new ApiError('timeout', 'Tempo de resposta excedido.');
          }

          throw new ApiError('parse', 'Resposta JSON inválida.', { status: response.status });
        }
      } else {
        var text = '';

        try {
          text = await response.text();
        } catch (error) {
          if (error && error.name === 'AbortError') {
            throw new ApiError('timeout', 'Tempo de resposta excedido.');
          }

          throw new ApiError('network', 'Falha ao ler a resposta.');
        }

        if (text.trim() !== '') {
          try {
            payload = JSON.parse(text);
          } catch (error) {
            payload = null;
          }
        }
      }

      if (!response.ok) {
        throw new ApiError('http', 'A API retornou um erro.', {
          status: response.status,
          payload: payload
        });
      }

      if (payload === null) {
        throw new ApiError('parse', 'Resposta vazia.', { status: response.status });
      }

      return payload;
    } finally {
      window.clearTimeout(timeoutId);
    }
  }

  function handlePredictError(error) {
    if (error instanceof ApiError && error.kind === 'http' &&
        (error.status === 400 || error.status === 422)) {
      var payload = error.payload && typeof error.payload === 'object' ? error.payload : {};
      var message = typeof payload.message === 'string' && payload.message.trim() !== ''
        ? payload.message.trim()
        : 'Dados inválidos.';
      var mapped = mapServerErrors(payload.details);

      if (mapped.size > 0) {
        clearAllFieldErrors();

        mapped.forEach(function (fieldMessage, name) {
          setFieldError(name, fieldMessage);
        });

        updateErrorSummary({ focus: true });
        showRequestError('Dados inválidos', message + ' Corrija os campos destacados.');
        renderResultError('Revise os dados destacados e selecione “Calcular risco” novamente.');
      } else {
        showRequestError('Dados inválidos', message, { focus: true });
        renderResultError(message);
      }

      resultStale.hidden = true;
      return;
    }

    var info = describeRequestError(error);

    showRequestError(info.title, info.message, { focus: true });
    renderResultError(info.short);
    resultStale.hidden = true;
  }

  function mapServerErrors(details) {
    var mapped = new Map();

    if (!details || typeof details !== 'object') {
      return mapped;
    }

    FIELD_CONFIG.forEach(function (config) {
      var value = details[config.name];

      if (typeof value === 'string' && value.trim() !== '') {
        mapped.set(config.name, value.trim());
      }
    });

    return mapped;
  }

  function describeRequestError(error) {
    if (error instanceof ApiError) {
      if (error.kind === 'timeout') {
        return {
          title: 'Tempo de resposta excedido',
          message: 'A API demorou mais que o esperado para responder. Verifique se o backend está ativo e tente novamente.',
          short: 'A API demorou para responder. Tente novamente.'
        };
      }

      if (error.kind === 'network') {
        return {
          title: 'Não foi possível conectar à API',
          message: 'Não foi possível acessar ' + apiBase + '. Verifique se o backend está em execução e se o acesso por este endereço é permitido.',
          short: 'Falha de conexão com a API. Verifique se o backend está em execução.'
        };
      }

      if (error.kind === 'http') {
        var status = error.status ? 'HTTP ' + error.status : 'erro HTTP';

        if (error.status >= 500) {
          return {
            title: 'Erro no servidor',
            message: 'A API retornou ' + status + '. Tente novamente em instantes.',
            short: 'A API encontrou um erro interno. Tente novamente.'
          };
        }

        if (error.status === 404) {
          return {
            title: 'Recurso não encontrado',
            message: 'O endpoint solicitado não foi encontrado (' + status + '). Verifique a base da API configurada.',
            short: 'Endpoint não encontrado na API.'
          };
        }

        return {
          title: 'Erro na requisição',
          message: 'A API retornou ' + status + '. Tente novamente.',
          short: 'A API retornou um erro. Tente novamente.'
        };
      }

      if (error.kind === 'parse' || error.kind === 'invalid') {
        return {
          title: 'Resposta inesperada da API',
          message: 'A API retornou uma resposta que não pôde ser interpretada. Tente novamente.',
          short: 'Resposta inesperada da API.'
        };
      }
    }

    return {
      title: 'Erro inesperado',
      message: 'Ocorreu um erro inesperado ao calcular o risco. Tente novamente.',
      short: 'Ocorreu um erro inesperado. Tente novamente.'
    };
  }

  function showRequestError(title, message, options) {
    requestErrorTitle.textContent = title;
    requestErrorText.textContent = message;
    requestError.hidden = false;

    if (options && options.focus) {
      requestError.focus();
    }
  }

  function hideRequestError() {
    requestError.hidden = true;
    requestErrorTitle.textContent = 'Não foi possível concluir o cálculo';
    requestErrorText.textContent = '';
  }

  /* Model info */

  async function loadModelInfo() {
    if (modelInfoLoading) {
      return;
    }

    modelInfoLoading = true;
    modelRetry.hidden = true;
    modelMetrics.hidden = true;
    modelMetrics.replaceChildren();
    modelMeta.textContent = '';
    modelNote.textContent = '';
    setModelStatus('loading', 'Consultando modelo…');

    try {
      var data = await requestJson('/model-info', {
        method: 'GET',
        headers: { 'Accept': 'application/json' }
      }, MODEL_INFO_TIMEOUT_MS);

      renderModelInfo(data);
    } catch (error) {
      setModelStatus('offline', 'Backend indisponível');
      modelNote.textContent = 'Não foi possível carregar as informações do modelo. Verifique se a API está em execução.';
      modelRetry.hidden = false;
    } finally {
      modelInfoLoading = false;
    }
  }

  function renderModelInfo(data) {
    if (!data || typeof data !== 'object') {
      throw new ApiError('parse', 'Informações do modelo inválidas.');
    }

    setModelStatus('online', 'Backend disponível');

    var model = normalizeModel(data.model);
    var metaParts = [];

    if (model) {
      if (model.name) {
        metaParts.push(model.name);
      }

      if (model.version) {
        metaParts.push('versão ' + model.version);
      }
    }

    if (Array.isArray(data.features) && data.features.length > 0) {
      metaParts.push(data.features.length + ' variáveis de entrada');
    }

    modelMeta.textContent = metaParts.length > 0
      ? 'Modelo: ' + metaParts.join(' · ')
      : 'Modelo não identificado pela API.';

    var metrics = getMetrics(data.metrics);

    if (metrics.length > 0) {
      var items = metrics.map(function (metric) {
        var item = document.createElement('div');
        var label = document.createElement('dt');
        var value = document.createElement('dd');

        item.className = 'metric';
        label.className = 'metric-label';
        label.textContent = METRIC_LABELS[metric.key];
        value.className = 'metric-value';
        value.textContent = percentFormatter.format(normalizeFraction(metric.value));
        item.appendChild(label);
        item.appendChild(value);

        return item;
      });

      modelMetrics.replaceChildren.apply(modelMetrics, items);
      modelMetrics.hidden = false;
      modelNote.textContent = 'Métricas do conjunto de avaliação informadas pela API.';
    } else {
      modelNote.textContent = 'Métricas não informadas pela API.';
    }
  }

  function getMetrics(metrics) {
    if (!metrics || typeof metrics !== 'object') {
      return [];
    }

    return Object.keys(METRIC_LABELS)
      .map(function (key) {
        return { key: key, value: toNumber(metrics[key]) };
      })
      .filter(function (metric) {
        return Number.isFinite(metric.value);
      });
  }

  function setModelStatus(kind, text) {
    modelStatus.className = 'status status--' + kind;
    modelStatusText.textContent = text;
  }

  /* Result rendering */

  function normalizePrediction(data) {
    if (!data || typeof data !== 'object') {
      return null;
    }

    var level = typeof data.risk_level === 'string' ? data.risk_level.toLowerCase() : '';
    var probability = toNumber(data.probability_high_risk);

    if (!Number.isFinite(probability) && data.probabilities && typeof data.probabilities === 'object') {
      probability = toNumber(data.probabilities.high_risk);
    }

    if (!Number.isFinite(probability)) {
      return null;
    }

    if (probability > 1 && probability <= 100) {
      probability = probability / 100;
    }

    if (probability < 0 || probability > 1) {
      return null;
    }

    var predictionValue = toNumber(data.prediction);
    var high = level === 'high' || (level !== 'low' && (predictionValue === 1 || probability >= 0.5));
    var label = typeof data.risk_label === 'string' && data.risk_label.trim() !== ''
      ? data.risk_label.trim()
      : (high ? 'Risco elevado' : 'Risco não elevado');
    var notHigh = Number.NaN;

    if (data.probabilities && typeof data.probabilities === 'object') {
      notHigh = toNumber(data.probabilities.not_high_risk);
    }

    if (notHigh > 1 && notHigh <= 100) {
      notHigh = notHigh / 100;
    }

    if (!Number.isFinite(notHigh) || notHigh < 0 || notHigh > 1) {
      notHigh = 1 - probability;
    }

    return {
      high: high,
      label: label,
      probability: probability,
      notHigh: notHigh,
      model: normalizeModel(data.model),
      disclaimer: typeof data.disclaimer === 'string' ? data.disclaimer.trim() : ''
    };
  }

  function normalizeModel(model) {
    if (!model) {
      return null;
    }

    if (typeof model === 'string') {
      return { name: model, version: '' };
    }

    if (typeof model === 'object') {
      var name = typeof model.name === 'string' ? model.name : '';
      var version = typeof model.version === 'string' ? model.version : '';

      if (name || version) {
        return { name: name, version: version };
      }
    }

    return null;
  }

  function normalizeFraction(value) {
    if (value > 1 && value <= 100) {
      return value / 100;
    }

    return Math.min(Math.max(value, 0), 1);
  }

  function createElement(tag, className, text) {
    var element = document.createElement(tag);

    if (className) {
      element.className = className;
    }

    if (text !== undefined) {
      element.textContent = text;
    }

    return element;
  }

  function renderResultEmpty() {
    var wrapper = createElement('div', 'result-empty');
    var icon = createElement('span', 'result-empty-icon', '◎');
    var title = createElement('p', 'result-empty-title', 'Aguardando dados');
    var text = createElement('p', 'result-empty-text', 'Preencha os seis campos e selecione “Calcular risco”.');

    icon.setAttribute('aria-hidden', 'true');
    wrapper.appendChild(icon);
    wrapper.appendChild(title);
    wrapper.appendChild(text);
    resultRegion.replaceChildren(wrapper);
    resultRegion.setAttribute('aria-busy', 'false');
  }

  function renderResultLoading() {
    var wrapper = createElement('div', 'result-loading');
    var spinner = createElement('span', 'spinner spinner--dark');
    var text = createElement('p', 'result-loading-text', 'Calculando risco…');

    spinner.setAttribute('aria-hidden', 'true');
    wrapper.appendChild(spinner);
    wrapper.appendChild(text);
    resultRegion.replaceChildren(wrapper);
    resultRegion.setAttribute('aria-busy', 'true');
  }

  function renderResultError(message) {
    var wrapper = createElement('div', 'result-error');
    var icon = createElement('span', 'result-error-icon', '!');
    var title = createElement('p', 'result-error-title', 'Cálculo não concluído');
    var text = createElement('p', 'result-error-text', message);

    icon.setAttribute('aria-hidden', 'true');
    wrapper.appendChild(icon);
    wrapper.appendChild(title);
    wrapper.appendChild(text);
    resultRegion.replaceChildren(wrapper);
    resultRegion.setAttribute('aria-busy', 'false');
  }

  function renderResult(result) {
    var isHigh = result.high;
    var tone = isHigh ? 'high' : 'low';
    var percentage = Math.round(result.probability * 1000) / 10;
    var probabilityText = percentFormatter.format(result.probability);
    var wrapper = createElement('div', 'result-content');

    var banner = createElement('div', 'result-banner result-banner--' + tone);
    var icon = createElement('span', 'result-icon', isHigh ? '!' : '✓');
    var bannerText = createElement('div', 'result-banner-text');
    var eyebrow = createElement('p', 'result-eyebrow', 'Classificação estimada');
    var label = createElement('p', 'result-label', result.label);

    icon.setAttribute('aria-hidden', 'true');
    bannerText.appendChild(eyebrow);
    bannerText.appendChild(label);
    banner.appendChild(icon);
    banner.appendChild(bannerText);
    wrapper.appendChild(banner);

    var probabilityLine = createElement('p', 'result-probability');
    var probabilityValue = createElement('span', 'result-probability-value', probabilityText);
    var probabilityCaption = createElement('span', 'result-probability-caption', 'de probabilidade de risco elevado');

    probabilityLine.appendChild(probabilityValue);
    probabilityLine.appendChild(probabilityCaption);
    wrapper.appendChild(probabilityLine);

    var progress = createElement('div', 'progress progress--' + tone);
    var progressFill = createElement('div', 'progress-fill');

    progress.setAttribute('role', 'progressbar');
    progress.setAttribute('aria-label', 'Probabilidade de risco elevado');
    progress.setAttribute('aria-valuemin', '0');
    progress.setAttribute('aria-valuemax', '100');
    progress.setAttribute('aria-valuenow', String(percentage));
    progress.setAttribute('aria-valuetext', probabilityText + ' de probabilidade de risco elevado');
    progressFill.style.width = percentage + '%';
    progressFill.setAttribute('aria-hidden', 'true');
    progress.appendChild(progressFill);
    wrapper.appendChild(progress);

    var breakdown = createElement('dl', 'probability-breakdown');
    breakdown.setAttribute('aria-label', 'Probabilidades estimadas');
    breakdown.appendChild(createProbabilityItem('Risco elevado', result.probability));
    breakdown.appendChild(createProbabilityItem('Risco não elevado', result.notHigh));
    wrapper.appendChild(breakdown);

    if (result.model) {
      var modelParts = [];

      if (result.model.name) {
        modelParts.push(result.model.name);
      }

      if (result.model.version) {
        modelParts.push('versão ' + result.model.version);
      }

      wrapper.appendChild(createElement('p', 'result-meta', 'Modelo: ' + modelParts.join(' · ')));
    }

    var disclaimer = createElement('p', 'disclaimer');
    disclaimer.appendChild(createElement('strong', null, 'Aviso:'));
    disclaimer.appendChild(document.createTextNode(' ' + DEFAULT_DISCLAIMER));
    wrapper.appendChild(disclaimer);

    if (result.disclaimer && result.disclaimer !== DEFAULT_DISCLAIMER) {
      wrapper.appendChild(createElement('p', 'disclaimer disclaimer--secondary', 'Nota do modelo: ' + result.disclaimer));
    }

    resultRegion.replaceChildren(wrapper);
    resultRegion.setAttribute('aria-busy', 'false');
    resultStale.hidden = true;

    if (resultTitle) {
      resultTitle.focus();
    }
  }

  function createProbabilityItem(label, value) {
    var item = createElement('div', 'probability-item');

    item.appendChild(createElement('dt', null, label));
    item.appendChild(createElement('dd', null, percentFormatter.format(value)));

    return item;
  }
})();
