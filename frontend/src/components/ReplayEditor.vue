<script setup lang="ts">
import { computed } from 'vue'
import { cloneData, normalizeReplayRunConfig, type CoverageMode, type ReplayRunConfig } from '../model'

const props = defineProps<{
  draft: ReplayRunConfig
}>()

const emit = defineEmits<{
  update: [draft: ReplayRunConfig]
}>()

const normalizedDraft = computed(() => normalizeReplayRunConfig(props.draft))

function mutate(mutator: (next: ReplayRunConfig) => void) {
  const next = normalizeReplayRunConfig(cloneData(props.draft))
  mutator(next)
  emit('update', next)
}

function readRangeValue(event: Event): number {
  return Number((event.target as HTMLInputElement).value)
}
</script>

<template>
  <div class="editor-stack">
    <details class="details-block" open>
      <summary>
        <strong>Replay 输入</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label class="wide-field">
            <span>Testcase JSON 路径</span>
            <input
              :value="normalizedDraft.replay.testcase_path"
              @input="mutate((next) => { next.replay.testcase_path = ($event.target as HTMLInputElement).value })"
            />
          </label>
        </div>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>Reporting</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label>
            <span>Coverage 模式</span>
            <select
              :value="normalizedDraft.reporting.coverage_collection"
              @change="mutate((next) => { next.reporting.coverage_collection = ($event.target as HTMLSelectElement).value as CoverageMode })"
            >
              <option value="off">off</option>
              <option value="light">light</option>
              <option value="full">full</option>
            </select>
          </label>
          <div class="wide-field">
            <span class="field-label">结果与清理开关</span>
            <div class="checkbox-grid">
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.emit_execution_json"
                  @change="mutate((next) => { next.reporting.emit_execution_json = ($event.target as HTMLInputElement).checked })"
                />
                <span>输出 execution JSON</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.emit_execution_markdown"
                  @change="mutate((next) => { next.reporting.emit_execution_markdown = ($event.target as HTMLInputElement).checked })"
                />
                <span>输出 execution Markdown</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.delete_successful_pass_artifacts"
                  @change="mutate((next) => { next.reporting.delete_successful_pass_artifacts = ($event.target as HTMLInputElement).checked })"
                />
                <span>删除成功 pass 产物</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.delete_successful_run_artifacts"
                  @change="mutate((next) => { next.reporting.delete_successful_run_artifacts = ($event.target as HTMLInputElement).checked })"
                />
                <span>删除成功 run 产物</span>
              </label>
              <label class="checkbox-chip">
                <input
                  type="checkbox"
                  :checked="normalizedDraft.reporting.dedup.enabled"
                  @change="mutate((next) => { next.reporting.dedup.enabled = ($event.target as HTMLInputElement).checked })"
                />
                <span>启用 diff 去重</span>
              </label>
            </div>
          </div>
        </div>
      </div>
    </details>

    <details class="details-block" open>
      <summary>
        <strong>运行环境</strong>
      </summary>
      <div class="details-content">
        <div class="form-grid">
          <label>
            <span>执行超时（秒）</span>
            <input
              type="number"
              min="1"
              :value="normalizedDraft.runtime.execution_timeout_seconds"
              @input="mutate((next) => { next.runtime.execution_timeout_seconds = Math.max(1, readRangeValue($event)) })"
            />
          </label>
        </div>
      </div>
    </details>
  </div>
</template>
