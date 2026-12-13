<script setup lang="ts">
import {
  Activity,
  Database,
  FileSearch,
  Lock,
  Play,
  Plug,
  RefreshCw,
  Save,
  Settings,
  Trash2,
} from '@lucide/vue'
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import ExperimentEditor from './components/ExperimentEditor.vue'
import ReplayEditor from './components/ReplayEditor.vue'
import ResultTreeNode from './components/ResultTreeNode.vue'
import StructuredValueView from './components/StructuredValueView.vue'
import {
  ApiRequestError,
  SERVICE_PASSWORD_HEADER,
  SERVICE_PASSWORD_STORAGE_KEY,
  buildResultHierarchy,
  cleanOptionalText,
  cloneData,
  createRunDraftCollection,
  documentToDraft,
  draftToDocument,
  formatHex,
  formatTime,
  isTerminalStatus,
  jobKindLabel,
  nodeHeaderTags,
  pluginCapabilityTone,
  pluginOverallTone,
  runKindApiPath,
  runKindLabel,
  setRunDraftByKind,
  statusClass,
  type ConfigListResponse,
  type ConfigRecord,
  type CoverageMode,
  type ExperimentConfig,
  type HealthResponse,
  type JobRecord,
  type JobResultResponse,
  type PageKey,
  type PasswordUpdateMode,
  type PluginsResponse,
  type ReplayCandidate,
  type ReplayRunConfig,
  type RunDraftCollection,
  type RunKind,
  type ServiceBootstrapResponse,
  type ServiceSettingsResponse,
} from './model'

const page = ref<PageKey>('run')
const health = ref<HealthResponse | null>(null)
const serviceBootstrap = ref<ServiceBootstrapResponse | null>(null)
const serviceSettings = ref<ServiceSettingsResponse | null>(null)
const configs = ref<ConfigRecord[]>([])
const draftTemplates = ref<RunDraftCollection | null>(null)
const configDrafts = ref<RunDraftCollection | null>(null)
const runDrafts = ref<RunDraftCollection | null>(null)
const plugins = ref<PluginsResponse | null>(null)
const jobs = ref<JobRecord[]>([])
const configKind = ref<RunKind>('diff')
const runKind = ref<RunKind>('diff')
const configSourceId = ref<string | null>(null)
const runSourceConfigId = ref<string | null>(null)
const configName = ref('未命名配置')
const configDescription = ref('')
const selectedJobId = ref<string | null>(null)
const jobInspectId = ref<string | null>(null)
const jobResult = ref<JobResultResponse | null>(null)
const quickReplayCandidateId = ref<string | null>(null)
const serviceModalOpen = ref(false)
const authModalOpen = ref(false)
const loginPassword = ref(readStoredServicePassword())
const serviceBindIp = ref('0.0.0.0')
const serviceBindPort = ref<number | null>(8333)
const servicePasswordMode = ref<PasswordUpdateMode>('keep')
const servicePasswordDraft = ref('')
const errorMessage = ref<string | null>(null)
const loading = ref({
  bootstrap: true,
  run: false,
  save: false,
  result: false,
  inspect: false,
  service: false,
  auth: false,
})

const servicePasswordRequired = computed(() => serviceBootstrap.value?.password_required === true)
const selectedJob = computed(() => jobs.value.find((job) => job.id === selectedJobId.value) ?? null)
const inspectedJob = computed(() => jobs.value.find((job) => job.id === jobInspectId.value) ?? null)
const selectedConfigMeta = computed(
  () => configs.value.find((config) => config.id === configSourceId.value) ?? null,
)
const currentConfigDraft = computed(() => configDrafts.value?.[configKind.value] ?? null)
const currentRunDraft = computed(() => runDrafts.value?.[runKind.value] ?? null)
const configOptionsForKind = computed(() =>
  configs.value.filter((config) => config.config.kind === configKind.value),
)
const runSourceOptions = computed(() =>
  configs.value.filter((config) => config.config.kind === runKind.value),
)
const statusOverview = computed(
  () =>
    [
      ['排队', health.value?.queued_jobs ?? 0],
      ['运行中', health.value?.running_jobs ?? 0],
      ['已完成', health.value?.completed_jobs ?? 0],
    ] as Array<[string, number]>,
)
const overviewType = computed(() => jobResult.value?.overview?.report_type ?? '')
const resultNodes = computed(() => buildResultHierarchy(jobResult.value))
const replayCandidatesByGroupId = computed<Record<string, ReplayCandidate>>(() =>
  Object.fromEntries(
    (jobResult.value?.replay_candidates ?? [])
      .filter((candidate) => !!candidate.group_id)
      .map((candidate) => [candidate.group_id!, candidate]),
  ) as Record<string, ReplayCandidate>,
)

function chipToneClass(color?: 'default' | 'success' | 'warning' | 'error' | 'blue' | 'cyan' | 'orange' | 'volcano') {
  if (color === 'success') return 'success'
  if (color === 'warning') return 'warn'
  if (color === 'error') return 'danger'
  if (color === 'blue' || color === 'cyan') return 'info'
  if (color === 'orange' || color === 'volcano') return 'warn'
  return 'muted'
}

function readStoredServicePassword() {
  if (typeof window === 'undefined') return ''
  return window.localStorage.getItem(SERVICE_PASSWORD_STORAGE_KEY)?.trim() ?? ''
}

function persistServicePassword(value: string) {
  if (typeof window === 'undefined') return
  const normalized = value.trim()
  if (normalized) {
    window.localStorage.setItem(SERVICE_PASSWORD_STORAGE_KEY, normalized)
  } else {
    window.localStorage.removeItem(SERVICE_PASSWORD_STORAGE_KEY)
  }
}

function authRequired() {
  return servicePasswordRequired.value && !readStoredServicePassword()
}

function syncServiceForm(next: ServiceSettingsResponse) {
  serviceBindIp.value = next.bind_ip
  serviceBindPort.value = next.bind_port
  servicePasswordMode.value = 'keep'
  servicePasswordDraft.value = ''
}

function cloneRunDraftCollection(collection: RunDraftCollection) {
  return cloneData(collection)
}

function resetConfigEditor() {
  if (!draftTemplates.value) return
  configSourceId.value = null
  const base = configDrafts.value
    ? cloneRunDraftCollection(configDrafts.value)
    : cloneRunDraftCollection(draftTemplates.value)
  setRunDraftByKind(base, configKind.value, cloneData(draftTemplates.value[configKind.value]))
  configDrafts.value = base
  configName.value = '未命名配置'
  configDescription.value = ''
}

function resetRunEditor() {
  if (!draftTemplates.value) return
  runSourceConfigId.value = null
  const base = runDrafts.value
    ? cloneRunDraftCollection(runDrafts.value)
    : cloneRunDraftCollection(draftTemplates.value)
  setRunDraftByKind(base, runKind.value, cloneData(draftTemplates.value[runKind.value]))
  runDrafts.value = base
}

function replaceConfigDraft(
  kind: RunKind,
  nextDraft: ExperimentConfig | ReplayRunConfig,
  nextName?: string,
  nextDescription?: string,
) {
  const base = configDrafts.value
    ? cloneRunDraftCollection(configDrafts.value)
    : draftTemplates.value
      ? cloneRunDraftCollection(draftTemplates.value)
      : null
  if (!base) return
  setRunDraftByKind(base, kind, cloneData(nextDraft))
  configDrafts.value = base
  configKind.value = kind
  if (nextName !== undefined) configName.value = nextName
  if (nextDescription !== undefined) configDescription.value = nextDescription
}

function replaceRunDraft(kind: RunKind, nextDraft: ExperimentConfig | ReplayRunConfig) {
  const base = runDrafts.value
    ? cloneRunDraftCollection(runDrafts.value)
    : draftTemplates.value
      ? cloneRunDraftCollection(draftTemplates.value)
      : null
  if (!base) return
  setRunDraftByKind(base, kind, cloneData(nextDraft))
  runDrafts.value = base
}

function updateConfigExperimentDraft(nextDraft: ExperimentConfig) {
  const base = configDrafts.value ? cloneRunDraftCollection(configDrafts.value) : null
  if (!base) return
  setRunDraftByKind(base, configKind.value, nextDraft)
  configDrafts.value = base
}

function updateConfigReplayDraft(nextDraft: ReplayRunConfig) {
  const base = configDrafts.value ? cloneRunDraftCollection(configDrafts.value) : null
  if (!base) return
  base.replay = nextDraft
  configDrafts.value = base
}

function updateRunExperimentDraft(nextDraft: ExperimentConfig) {
  const base = runDrafts.value ? cloneRunDraftCollection(runDrafts.value) : null
  if (!base) return
  setRunDraftByKind(base, runKind.value, nextDraft)
  runDrafts.value = base
}

function updateRunReplayDraft(nextDraft: ReplayRunConfig) {
  const base = runDrafts.value ? cloneRunDraftCollection(runDrafts.value) : null
  if (!base) return
  base.replay = nextDraft
  runDrafts.value = base
}

function handleRequestError(error: unknown, fallbackMessage?: string) {
  if (error instanceof ApiRequestError && error.status === 401) {
    persistServicePassword('')
    loginPassword.value = ''
    authModalOpen.value = true
    errorMessage.value = '需要服务密码'
    return
  }
  errorMessage.value = error instanceof Error ? error.message : fallbackMessage ?? String(error)
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const password = readStoredServicePassword()
  const response = await fetch(path, {
    ...init,
    headers: {
      'Content-Type': 'application/json',
      ...(password ? { [SERVICE_PASSWORD_HEADER]: password } : {}),
      ...(init?.headers ?? {}),
    },
  })
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`
    try {
      const payload = await response.json()
      message = payload.error ?? message
    } catch {
      message = await response.text()
    }
    throw new ApiRequestError(response.status, message)
  }
  return response.json() as Promise<T>
}

async function refreshHealth() {
  health.value = await api<HealthResponse>('/api/health')
}

async function refreshServiceBootstrap() {
  const data = await api<ServiceBootstrapResponse>('/api/service/bootstrap')
  serviceBootstrap.value = data
  if (!data.password_required) {
    authModalOpen.value = false
  }
  return data
}

async function refreshServiceSettings(resetForm = false) {
  const data = await api<ServiceSettingsResponse>('/api/service/settings')
  serviceSettings.value = data
  if (resetForm) {
    syncServiceForm(data)
  }
  return data
}

async function refreshConfigs() {
  const data = await api<ConfigListResponse>('/api/configs')
  const nextTemplates = createRunDraftCollection(data.draft_templates)
  configs.value = data.configs
  draftTemplates.value = nextTemplates
  if (!configDrafts.value) {
    configDrafts.value = cloneRunDraftCollection(nextTemplates)
    configName.value = '未命名配置'
    configDescription.value = ''
  }
  if (!runDrafts.value) {
    runDrafts.value = cloneRunDraftCollection(nextTemplates)
  }
}

async function refreshPlugins() {
  plugins.value = await api<PluginsResponse>('/api/plugins')
}

async function refreshJobs() {
  jobs.value = await api<JobRecord[]>('/api/jobs')
  if (!selectedJobId.value && jobs.value.length > 0) {
    selectedJobId.value = jobs.value[0].id
  }
}

async function refreshResult(jobId: string) {
  loading.value.result = true
  try {
    jobResult.value = await api<JobResultResponse>(`/api/jobs/${encodeURIComponent(jobId)}/result`)
  } finally {
    loading.value.result = false
  }
}

async function bootstrap() {
  loading.value.bootstrap = true
  try {
    const [service] = await Promise.all([refreshServiceBootstrap(), refreshHealth()])
    if (service.password_required && !readStoredServicePassword()) {
      authModalOpen.value = true
      return
    }
    await Promise.all([refreshServiceSettings(true), refreshConfigs(), refreshPlugins(), refreshJobs()])
  } catch (error) {
    handleRequestError(error)
  } finally {
    loading.value.bootstrap = false
  }
}

async function refreshAll() {
  try {
    await Promise.all([refreshHealth(), refreshServiceBootstrap()])
    if (authRequired()) return
    await Promise.all([
      refreshServiceSettings(true),
      refreshConfigs(),
      refreshPlugins(),
      refreshJobs(),
      selectedJobId.value ? refreshResult(selectedJobId.value) : Promise.resolve(),
    ])
  } catch (error) {
    handleRequestError(error)
  }
}

function loadConfigIntoEditor(config: ConfigRecord) {
  configSourceId.value = config.id
  replaceConfigDraft(config.config.kind, documentToDraft(config.config), config.name, config.description ?? '')
}

function fillRunFromConfig(config: ConfigRecord) {
  runSourceConfigId.value = config.id
  const kind = config.config.kind
  runKind.value = kind
  replaceRunDraft(kind, documentToDraft(config.config))
}

async function saveConfig(mode: 'create' | 'update') {
  if (!configDrafts.value) return
  try {
    loading.value.save = true
    const currentDraft = configDrafts.value[configKind.value]
    const payload = {
      name: configName.value.trim() || '未命名配置',
      description: cleanOptionalText(configDescription.value),
      config: draftToDocument(configKind.value, currentDraft),
    }
    const saved =
      mode === 'update' && configSourceId.value
        ? await api<ConfigRecord>(`/api/configs/${encodeURIComponent(configSourceId.value)}`, {
            method: 'PUT',
            body: JSON.stringify(payload),
          })
        : await api<ConfigRecord>('/api/configs', {
            method: 'POST',
            body: JSON.stringify(payload),
          })
    await refreshConfigs()
    configSourceId.value = saved.id
    replaceConfigDraft(saved.config.kind, documentToDraft(saved.config), saved.name, saved.description ?? '')
  } catch (error) {
    handleRequestError(error)
  } finally {
    loading.value.save = false
  }
}

async function deleteConfig(config: ConfigRecord) {
  if (!window.confirm(`删除 ${config.name}？`)) return
  try {
    await api(`/api/configs/${encodeURIComponent(config.id)}`, { method: 'DELETE' })
    if (configSourceId.value === config.id) {
      resetConfigEditor()
    }
    if (runSourceConfigId.value === config.id) {
      runSourceConfigId.value = null
    }
    await refreshConfigs()
  } catch (error) {
    handleRequestError(error)
  }
}

async function launchRun(kind: RunKind) {
  if (!runDrafts.value) return
  try {
    loading.value.run = true
    const currentDraft = runDrafts.value[kind]
    const job = await api<JobRecord>(runKindApiPath(kind), {
      method: 'POST',
      body: JSON.stringify({ config: draftToDocument(kind, currentDraft).config }),
    })
    selectedJobId.value = job.id
    page.value = 'jobs'
    await refreshJobs()
  } catch (error) {
    handleRequestError(error)
  } finally {
    loading.value.run = false
  }
}

async function launchReplayFromResult(candidate: ReplayCandidate) {
  if (!selectedJobId.value) return
  try {
    quickReplayCandidateId.value = candidate.id
    const job = await api<JobRecord>(`/api/jobs/${encodeURIComponent(selectedJobId.value)}/replay`, {
      method: 'POST',
      body: JSON.stringify({ candidate_id: candidate.id }),
    })
    selectedJobId.value = job.id
    page.value = 'jobs'
    await refreshJobs()
  } catch (error) {
    handleRequestError(error)
  } finally {
    quickReplayCandidateId.value = null
  }
}

async function openServiceSettings() {
  try {
    loading.value.service = true
    await refreshServiceSettings(true)
    serviceModalOpen.value = true
  } catch (error) {
    handleRequestError(error)
  } finally {
    loading.value.service = false
  }
}

async function saveServiceSettings() {
  const bindIp = serviceBindIp.value.trim()
  if (!bindIp) {
    errorMessage.value = '请输入监听 IP'
    return
  }
  if (!serviceBindPort.value || serviceBindPort.value < 1 || serviceBindPort.value > 65535) {
    errorMessage.value = '端口必须在 1 到 65535 之间'
    return
  }

  let passwordUpdate: { mode: PasswordUpdateMode; value?: string } = { mode: 'keep' }
  if (servicePasswordMode.value === 'clear') {
    passwordUpdate = { mode: 'clear' }
  } else if (servicePasswordMode.value === 'set') {
    const nextPassword = servicePasswordDraft.value.trim()
    if (!nextPassword) {
      errorMessage.value = '新密码不能为空'
      return
    }
    passwordUpdate = { mode: 'set', value: nextPassword }
  }

  try {
    loading.value.service = true
    const saved = await api<ServiceSettingsResponse>('/api/service/settings', {
      method: 'PUT',
      body: JSON.stringify({
        bind_ip: bindIp,
        bind_port: serviceBindPort.value,
        password_update: passwordUpdate,
      }),
    })
    if (servicePasswordMode.value === 'set') {
      persistServicePassword(servicePasswordDraft.value.trim())
      loginPassword.value = servicePasswordDraft.value.trim()
    } else if (servicePasswordMode.value === 'clear') {
      persistServicePassword('')
      loginPassword.value = ''
    }
    serviceSettings.value = saved
    syncServiceForm(saved)
    await refreshServiceBootstrap()
    serviceModalOpen.value = false
  } catch (error) {
    handleRequestError(error)
  } finally {
    loading.value.service = false
  }
}

async function unlockWithPassword() {
  const password = loginPassword.value.trim()
  if (!password) {
    errorMessage.value = '请输入服务密码'
    return
  }
  persistServicePassword(password)
  try {
    loading.value.auth = true
    await Promise.all([
      refreshServiceSettings(true),
      refreshConfigs(),
      refreshPlugins(),
      refreshJobs(),
      selectedJobId.value ? refreshResult(selectedJobId.value) : Promise.resolve(),
    ])
    authModalOpen.value = false
    errorMessage.value = null
  } catch (error) {
    persistServicePassword('')
    loginPassword.value = ''
    if (error instanceof ApiRequestError && error.status === 401) {
      errorMessage.value = '密码错误'
      return
    }
    handleRequestError(error)
  } finally {
    loading.value.auth = false
  }
}

function openJobInspect(jobId: string) {
  jobInspectId.value = jobId
}

async function refreshInspectJob() {
  loading.value.inspect = true
  try {
    await refreshJobs()
  } finally {
    loading.value.inspect = false
  }
}

function pluginCapabilityGroups(plugin: PluginsResponse['plugins'][number]) {
  return [
    {
      title: 'ISA',
      items: plugin.capabilities.filter((item) => ['rv32', 'rv64'].includes(item.key)),
    },
    {
      title: '访存',
      items: plugin.capabilities.filter((item) => ['aligned', 'unaligned'].includes(item.key)),
    },
    {
      title: 'Coverage',
      items: plugin.capabilities.filter((item) =>
        ['coverage_off', 'coverage_light', 'coverage_full'].includes(item.key),
      ),
    },
  ]
}

let pollTimer: number | undefined

onMounted(async () => {
  await bootstrap()
  pollTimer = window.setInterval(() => {
    const selectedStatus = jobs.value.find((job) => job.id === selectedJobId.value)?.status
    refreshHealth().catch(() => undefined)
    refreshServiceBootstrap().catch(() => undefined)
    if (authRequired()) return
    refreshJobs().catch(() => undefined)
    if (selectedJobId.value && selectedStatus && !isTerminalStatus(selectedStatus)) {
      refreshResult(selectedJobId.value).catch(() => undefined)
    }
  }, 3000)
})

onUnmounted(() => {
  if (pollTimer) window.clearInterval(pollTimer)
})

watch(selectedJobId, (jobId) => {
  if (!jobId) {
    jobResult.value = null
    return
  }
  if (authRequired()) return
  refreshResult(jobId).catch((error) => handleRequestError(error))
})

watch(configKind, () => {
  if (!configSourceId.value) return
  const selected = configs.value.find((config) => config.id === configSourceId.value)
  if (!selected || selected.config.kind !== configKind.value) {
    configSourceId.value = null
  }
})

watch(runKind, () => {
  if (!runSourceConfigId.value) return
  const selected = configs.value.find((config) => config.id === runSourceConfigId.value)
  if (!selected || selected.config.kind !== runKind.value) {
    runSourceConfigId.value = null
  }
})
</script>

<template>
  <div v-if="loading.bootstrap" class="app-loading">Loading...</div>
  <div v-else class="shell">
    <aside class="shell-sidebar">
      <div class="brand">
        <div class="brand-kicker">RISC-V Fuzz</div>
        <h1>Workbench</h1>
      </div>
      <nav class="side-nav">
        <button :class="{ active: page === 'plugins' }" @click="page = 'plugins'">
          <Plug :size="16" />
          <span>Plugins</span>
        </button>
        <button :class="{ active: page === 'configs' }" @click="page = 'configs'">
          <Save :size="16" />
          <span>Configs</span>
        </button>
        <button :class="{ active: page === 'run' }" @click="page = 'run'">
          <Play :size="16" />
          <span>Run</span>
        </button>
        <button :class="{ active: page === 'jobs' }" @click="page = 'jobs'">
          <Database :size="16" />
          <span>Jobs</span>
        </button>
        <button :class="{ active: page === 'results' }" @click="page = 'results'">
          <FileSearch :size="16" />
          <span>Results</span>
        </button>
      </nav>
    </aside>

    <main class="shell-main">
      <header class="topbar">
        <div class="stats-row">
          <div v-for="[label, value] in statusOverview" :key="label" class="stat-box">
            <span>{{ label }}</span>
            <strong>{{ value }}</strong>
          </div>
        </div>
        <div class="topbar-actions">
          <span class="version-tag">v{{ health?.version ?? '—' }}</span>
          <span v-if="serviceBootstrap" class="version-tag">
            {{ serviceBootstrap.bind_ip }}:{{ serviceBootstrap.bind_port }}
          </span>
          <button class="tool-button" :disabled="loading.service" @click="openServiceSettings">
            <Settings :size="16" />
            服务设置
          </button>
          <button class="tool-button" @click="refreshAll">
            <RefreshCw :size="16" />
            刷新
          </button>
        </div>
      </header>

      <section class="content">
        <div v-if="errorMessage" class="alert error">
          <strong>请求失败</strong>
          <p>{{ errorMessage }}</p>
        </div>

        <div v-if="authRequired()" class="alert info">
          <strong>服务已启用密码保护</strong>
          <p>先输入服务密码，再加载插件、配置、任务和结果。</p>
          <div class="button-row" style="margin-top: 12px">
            <button class="tool-button" @click="authModalOpen = true">
              <Lock :size="16" />
              输入密码
            </button>
          </div>
        </div>

        <template v-if="page === 'plugins'">
          <div class="hero">
            <h2>Plugins</h2>
          </div>
          <div v-if="plugins?.load_error" class="alert error">
            <strong>插件加载失败</strong>
            <p>{{ plugins.load_error }}</p>
          </div>
          <div class="plugin-grid">
            <article v-for="plugin in plugins?.plugins ?? []" :key="plugin.core_id" class="panel">
              <header class="panel-head">
                <div class="panel-title">
                  <Activity :size="16" />
                  <strong>{{ plugin.core_id }}</strong>
                </div>
                <span class="label-chip" :class="pluginOverallTone(plugin).className">
                  {{ pluginOverallTone(plugin).label }}
                </span>
              </header>

              <div class="summary-list">
                <div class="summary-item">
                  <span>能力概览</span>
                  <strong>
                    {{ plugin.capabilities.filter((item) => item.enabled).length }} /
                    {{ plugin.capabilities.length }} 已启用
                  </strong>
                </div>
                <div class="summary-item">
                  <span>程序内存</span>
                  <strong>{{ formatHex(plugin.metadata.program_mem_range[0]) }} - {{ formatHex(plugin.metadata.program_mem_range[1]) }}</strong>
                </div>
              </div>

              <div class="plugin-capability-groups">
                <div
                  v-for="group in pluginCapabilityGroups(plugin)"
                  :key="`${plugin.core_id}-${group.title}`"
                  class="plugin-capability-group"
                >
                  <div class="plugin-group-title">{{ group.title }}</div>
                  <div class="plugin-capability-list">
                    <div
                      v-for="item in group.items"
                      :key="`${plugin.core_id}-${item.key}`"
                      class="plugin-capability-item"
                    >
                      <span class="chip muted">{{ item.label }}</span>
                      <span class="chip" :class="pluginCapabilityTone(item.state).className">
                        {{ pluginCapabilityTone(item.state).label }}
                      </span>
                      <button class="help-dot" :title="item.reason">?</button>
                    </div>
                  </div>
                </div>
              </div>
            </article>
          </div>
        </template>

        <template v-if="page === 'configs'">
          <section class="panel">
            <header class="panel-head">
              <strong>配置文件编辑 · {{ runKindLabel(configKind) }}</strong>
            </header>

            <div class="page-toolbar single-card-toolbar">
              <label class="toolbar-field">
                <span>配置类型</span>
                <select :value="configKind" @change="configKind = ($event.target as HTMLSelectElement).value as RunKind">
                  <option value="diff">Diff</option>
                  <option value="diff-spike">Diff Spike</option>
                  <option value="replay">Replay</option>
                </select>
              </label>

              <label class="toolbar-field toolbar-field-wide">
                <span>选择配置</span>
                <select
                  :value="configSourceId ?? ''"
                  @change="
                    ($event.target as HTMLSelectElement).value
                      ? loadConfigIntoEditor(
                          configOptionsForKind.find(
                            (config) => config.id === ($event.target as HTMLSelectElement).value,
                          )!,
                        )
                      : resetConfigEditor()
                  "
                >
                  <option value="">选择一个配置</option>
                  <option v-for="config in configOptionsForKind" :key="config.id" :value="config.id">
                    {{ config.name }}
                  </option>
                </select>
              </label>

              <div class="button-row">
                <button class="tool-button" @click="resetConfigEditor">新建配置</button>
                <button
                  v-if="selectedConfigMeta"
                  class="tool-button"
                  @click="deleteConfig(selectedConfigMeta)"
                >
                  <Trash2 :size="16" />
                  删除
                </button>
              </div>
            </div>

            <div class="form-grid editor-meta-grid">
              <label>
                <span>名称</span>
                <input v-model="configName" />
              </label>
              <label class="wide-field">
                <span>描述</span>
                <textarea v-model="configDescription" rows="3" />
              </label>
            </div>

            <div v-if="selectedConfigMeta" class="summary-list compact-summary-list">
              <div class="summary-item">
                <span>创建时间</span>
                <strong>{{ formatTime(selectedConfigMeta.created_at_ms) }}</strong>
              </div>
              <div class="summary-item">
                <span>更新时间</span>
                <strong>{{ formatTime(selectedConfigMeta.updated_at_ms) }}</strong>
              </div>
            </div>

            <div class="button-row section-actions">
              <button class="tool-button" :disabled="loading.save" @click="saveConfig('create')">
                <Save :size="16" />
                另存为新配置
              </button>
              <button
                class="primary-button"
                :disabled="loading.save || !configSourceId"
                @click="saveConfig('update')"
              >
                <Save :size="16" />
                覆盖当前配置
              </button>
            </div>

            <ExperimentEditor
              v-if="currentConfigDraft && configKind !== 'replay'"
              :draft="currentConfigDraft as ExperimentConfig"
              :plugins="plugins?.plugins ?? []"
              :runner-scope="configKind"
              :core-selection-label="configKind === 'diff-spike' ? '对比目标 Core' : '目标 Core'"
              @update="updateConfigExperimentDraft"
            />
            <ReplayEditor
              v-else-if="currentConfigDraft"
              :draft="currentConfigDraft as ReplayRunConfig"
              @update="updateConfigReplayDraft"
            />
            <div v-else class="empty-box">没有可编辑配置</div>
          </section>
        </template>

        <template v-if="page === 'run'">
          <section class="panel">
            <header class="panel-head">
              <strong>Run 参数 · {{ runKindLabel(runKind) }}</strong>
            </header>

            <div class="tab-strip">
              <button :class="{ active: runKind === 'diff' }" @click="runKind = 'diff'">Diff</button>
              <button :class="{ active: runKind === 'diff-spike' }" @click="runKind = 'diff-spike'">Diff Spike</button>
              <button :class="{ active: runKind === 'replay' }" @click="runKind = 'replay'">Replay</button>
            </div>

            <div class="page-toolbar single-card-toolbar">
              <label class="toolbar-field toolbar-field-wide">
                <span>快速填充配置</span>
                <select :value="runSourceConfigId ?? ''" @change="runSourceConfigId = ($event.target as HTMLSelectElement).value || null">
                  <option value="">选择一个配置</option>
                  <option v-for="config in runSourceOptions" :key="config.id" :value="config.id">
                    {{ config.name }}
                  </option>
                </select>
              </label>
              <div class="button-row">
                <button
                  class="tool-button"
                  :disabled="!runSourceConfigId"
                  @click="
                    runSourceConfigId &&
                      fillRunFromConfig(
                        runSourceOptions.find((config) => config.id === runSourceConfigId)!,
                      )
                  "
                >
                  从配置填充
                </button>
                <button class="tool-button" @click="resetRunEditor">恢复默认</button>
                <button class="primary-button" :disabled="loading.run" @click="launchRun(runKind)">
                  <Play :size="16" />
                  启动 {{ runKindLabel(runKind) }}
                </button>
              </div>
            </div>

            <ExperimentEditor
              v-if="currentRunDraft && runKind !== 'replay'"
              :draft="currentRunDraft as ExperimentConfig"
              :plugins="plugins?.plugins ?? []"
              :runner-scope="runKind"
              :core-selection-label="runKind === 'diff-spike' ? '对比目标 Core' : '目标 Core'"
              @update="updateRunExperimentDraft"
            />
            <ReplayEditor
              v-else-if="currentRunDraft"
              :draft="currentRunDraft as ReplayRunConfig"
              @update="updateRunReplayDraft"
            />
            <div v-else class="empty-box">没有可运行草稿</div>
          </section>
        </template>

        <template v-if="page === 'jobs'">
          <section class="panel">
            <header class="panel-head">
              <strong>任务列表</strong>
            </header>

            <div class="table-scroll">
              <table class="jobs-table">
                <thead>
                  <tr>
                    <th>任务</th>
                    <th>状态</th>
                    <th>创建时间</th>
                    <th>信息</th>
                    <th>事件</th>
                    <th>操作</th>
                  </tr>
                </thead>
                <tbody>
                  <tr v-for="job in jobs" :key="job.id">
                    <td>
                      <div class="job-primary">{{ job.id }}</div>
                      <small>{{ jobKindLabel(job.kind) }}</small>
                    </td>
                    <td>
                      <span class="status-pill" :class="statusClass(job.status)">
                        {{ job.status }}
                      </span>
                    </td>
                    <td>{{ formatTime(job.created_at_ms) }}</td>
                    <td>{{ job.message ?? '—' }}</td>
                    <td>{{ job.events.length }}</td>
                    <td>
                      <div class="button-row">
                        <button class="link-button" @click="openJobInspect(job.id)">过程</button>
                        <button
                          class="link-button"
                          @click="
                            selectedJobId = job.id;
                            page = 'results'
                          "
                        >
                          结果
                        </button>
                      </div>
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </section>
        </template>

        <template v-if="page === 'results'">
          <div class="results-stack">
            <section class="panel">
              <header class="panel-head">
                <strong>结果选择</strong>
                <button
                  class="tool-button"
                  :disabled="!selectedJobId || loading.result"
                  @click="selectedJobId && refreshResult(selectedJobId)"
                >
                  <RefreshCw :size="16" :class="{ spinning: loading.result }" />
                  刷新结果
                </button>
              </header>

              <div class="result-picker">
                <select :value="selectedJobId ?? ''" @change="selectedJobId = ($event.target as HTMLSelectElement).value || null">
                  <option value="">选择任务</option>
                  <option v-for="job in jobs" :key="job.id" :value="job.id">
                    {{ job.id }} · {{ jobKindLabel(job.kind) }} · {{ job.status }}
                  </option>
                </select>
                <div v-if="jobResult || selectedJob" class="chip-row">
                  <span v-if="selectedJob && isTerminalStatus(selectedJob.status)" class="chip muted">
                    已停止自动刷新
                  </span>
                  <span v-else-if="selectedJob" class="chip info">运行中自动刷新</span>
                  <span v-if="jobResult" class="chip info">{{ jobKindLabel(jobResult.kind) }}</span>
                  <span v-if="jobResult" class="chip muted">{{ jobResult.status }}</span>
                </div>
              </div>
            </section>

            <section v-if="jobResult?.message" class="panel">
              <div class="alert info">
                <strong>{{ jobResult.message }}</strong>
              </div>
            </section>

            <section v-if="jobResult?.overview" class="panel">
              <header class="panel-head">
                <strong>总览</strong>
              </header>

              <div v-if="overviewType === 'final_diff_summary'" class="stat-grid">
                <div class="stat-box">
                  <span>初始测试指令</span>
                  <strong>{{ jobResult.overview?.initial_test_instruction_count ?? 0 }}</strong>
                </div>
                <div class="stat-box">
                  <span>最终测试指令</span>
                  <strong>{{ jobResult.overview?.final_test_instruction_count ?? 0 }}</strong>
                </div>
                <div class="stat-box">
                  <span>异常触发筛选轮数</span>
                  <strong>{{ jobResult.overview?.exception_removal_rounds ?? 0 }}</strong>
                </div>
                <div class="stat-box">
                  <span>写差异移除轮数</span>
                  <strong>{{ jobResult.overview?.write_removal_rounds ?? 0 }}</strong>
                </div>
              </div>

              <div v-else-if="overviewType === 'generation_summary'" class="stat-grid">
                <div class="stat-box">
                  <span>Core</span>
                  <strong>{{ jobResult.overview?.core_id ?? '—' }}</strong>
                </div>
                <div class="stat-box">
                  <span>ISA</span>
                  <strong>{{ jobResult.overview?.isa_base ?? '—' }}</strong>
                </div>
                <div class="stat-box">
                  <span>Hart 数</span>
                  <strong>{{ jobResult.overview?.hart_count ?? 0 }}</strong>
                </div>
                <div class="stat-box">
                  <span>Init 指令</span>
                  <strong>{{ jobResult.overview?.init_instruction_count ?? 0 }}</strong>
                </div>
                <div class="stat-box">
                  <span>Test 指令</span>
                  <strong>{{ jobResult.overview?.test_instruction_count ?? 0 }}</strong>
                </div>
              </div>

              <div v-else-if="overviewType === 'job_status'" class="summary-list">
                <div class="summary-item">
                  <span>任务编号</span>
                  <strong>{{ jobResult.overview?.job?.id ?? '—' }}</strong>
                </div>
                <div class="summary-item">
                  <span>任务状态</span>
                  <strong>{{ jobResult.overview?.job?.status ?? '—' }}</strong>
                </div>
                <div class="summary-item">
                  <span>任务类型</span>
                  <strong>{{ jobResult.overview?.job?.kind ?? '—' }}</strong>
                </div>
                <div class="summary-item">
                  <span>事件数</span>
                  <strong>{{ jobResult.overview?.job?.event_count ?? 0 }}</strong>
                </div>
              </div>

              <StructuredValueView v-else :value="jobResult.overview" />
            </section>

            <section
              v-if="jobResult && (resultNodes.length || jobResult.replay_candidates.length)"
              class="panel"
            >
              <header class="panel-head">
                <strong>结果层次</strong>
              </header>

              <div class="details-stack">
                <details
                  v-for="node in resultNodes"
                  :key="node.id"
                  class="details-block result-tree-node"
                >
                  <summary>
                    <div class="details-summary-body">
                      <strong>{{ node.title }}</strong>
                      <div class="button-row">
                        <div class="chip-row">
                          <span
                            v-for="tag in nodeHeaderTags(node)"
                            :key="`${node.id}-${tag.key}`"
                            class="chip"
                            :class="chipToneClass(tag.color)"
                          >
                            {{ tag.label }}
                          </span>
                        </div>
                        <button
                          v-if="replayCandidatesByGroupId[node.id]"
                          class="tool-button compact-button"
                          :disabled="quickReplayCandidateId === replayCandidatesByGroupId[node.id].id"
                          @click.stop.prevent="launchReplayFromResult(replayCandidatesByGroupId[node.id])"
                        >
                          {{
                            quickReplayCandidateId === replayCandidatesByGroupId[node.id].id
                              ? '启动中…'
                              : 'Replay'
                          }}
                        </button>
                      </div>
                    </div>
                  </summary>
                  <div class="details-content">
                    <ResultTreeNode
                      :node="node"
                      :replay-candidates-by-group-id="replayCandidatesByGroupId"
                      :quick-replay-candidate-id="quickReplayCandidateId"
                      @launch-replay="launchReplayFromResult"
                    />
                  </div>
                </details>
              </div>
            </section>

            <section
              v-if="
                selectedJobId &&
                jobResult &&
                !resultNodes.length &&
                !jobResult.overview
              "
              class="panel empty-box"
            >
              该任务目前没有可视化结果
            </section>
          </div>
        </template>
      </section>
    </main>

    <div v-if="serviceModalOpen" class="modal-backdrop" @click.self="serviceModalOpen = false">
      <div class="modal-card">
        <h3>服务设置</h3>
        <p>监听地址和密码都来自服务配置文件。修改后会写回配置文件，IP/端口修改可能需要重启服务才会生效。</p>
        <div class="form-grid">
          <label>
            <span>监听 IP</span>
            <input v-model="serviceBindIp" />
          </label>
          <label>
            <span>监听端口</span>
            <input v-model.number="serviceBindPort" type="number" min="1" max="65535" />
          </label>
        </div>
        <label style="display: grid; gap: 8px; margin-top: 16px">
          <span>密码策略</span>
          <select v-model="servicePasswordMode">
            <option value="keep">
              {{ serviceSettings?.password_enabled ? '保持当前密码' : '保持无密码' }}
            </option>
            <option value="clear">禁用密码</option>
            <option value="set">设置新密码</option>
          </select>
        </label>
        <label v-if="servicePasswordMode === 'set'" style="display: grid; gap: 8px; margin-top: 16px">
          <span>新密码</span>
          <input v-model="servicePasswordDraft" type="password" />
        </label>
        <div class="button-row" style="margin-top: 16px">
          <button class="tool-button" @click="serviceModalOpen = false">取消</button>
          <button class="primary-button" :disabled="loading.service" @click="saveServiceSettings">保存</button>
        </div>
      </div>
    </div>

    <div
      v-if="authModalOpen"
      class="modal-backdrop"
      @click.self="serviceBootstrap?.password_required ? undefined : (authModalOpen = false)"
    >
      <div class="modal-card">
        <h3>输入服务密码</h3>
        <p>服务配置文件已启用密码保护。输入当前密码后，前端会继续加载配置、任务和结果。</p>
        <input
          v-model="loginPassword"
          type="password"
          placeholder="当前服务密码"
          @keydown.enter.prevent="unlockWithPassword"
        />
        <div class="button-row" style="margin-top: 16px">
          <button v-if="!serviceBootstrap?.password_required" class="tool-button" @click="authModalOpen = false">
            取消
          </button>
          <button class="primary-button" :disabled="loading.auth" @click="unlockWithPassword">
            解锁
          </button>
        </div>
      </div>
    </div>

    <div v-if="jobInspectId && inspectedJob" class="modal-backdrop" @click.self="jobInspectId = null">
      <div class="modal-card wide-modal">
        <div class="panel-head">
          <div>
            <h3>任务过程 · {{ inspectedJob.id }}</h3>
            <p class="modal-subtitle">{{ jobKindLabel(inspectedJob.kind) }}</p>
          </div>
          <div class="button-row">
            <button
              class="link-button"
              @click="
                selectedJobId = inspectedJob.id;
                page = 'results';
                jobInspectId = null
              "
            >
              转到结果页
            </button>
            <button class="tool-button" :disabled="loading.inspect" @click="refreshInspectJob">
              <RefreshCw :size="16" :class="{ spinning: loading.inspect }" />
              刷新过程
            </button>
          </div>
        </div>

        <div class="summary-list compact-summary-list">
          <div class="summary-item">
            <span>类型</span>
            <strong>{{ jobKindLabel(inspectedJob.kind) }}</strong>
          </div>
          <div class="summary-item">
            <span>状态</span>
            <strong>{{ inspectedJob.status }}</strong>
          </div>
          <div class="summary-item">
            <span>创建时间</span>
            <strong>{{ formatTime(inspectedJob.created_at_ms) }}</strong>
          </div>
          <div class="summary-item">
            <span>结束时间</span>
            <strong>{{ formatTime(inspectedJob.finished_at_ms) }}</strong>
          </div>
          <div class="summary-item wide-summary-item">
            <span>消息</span>
            <strong>{{ inspectedJob.message ?? '—' }}</strong>
          </div>
        </div>

        <div class="details-stack" style="margin-top: 16px">
          <strong>运行事件</strong>
          <div class="event-log modal-event-log">
            <div v-if="inspectedJob.events.length === 0" class="empty-box">暂无事件</div>
            <template v-else>
              <div
                v-for="(event, index) in inspectedJob.events"
                :key="`${event.timestamp_ms}-${index}`"
                class="event-line"
              >
                <span>{{ new Date(event.timestamp_ms).toLocaleTimeString() }}</span>
                <span>{{ event.stream }}</span>
                <span>{{ event.line }}</span>
              </div>
            </template>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>
