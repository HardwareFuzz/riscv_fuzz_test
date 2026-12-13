<script setup lang="ts">
defineOptions({ name: 'ResultTreeNode' })

import { computed } from 'vue'
import ExecutionReportView from './ExecutionReportView.vue'
import ResultSectionView from './ResultSectionView.vue'
import {
  executionReportHeaderTags,
  nodeHeaderTags,
  type HeaderTagSpec,
  type ReplayCandidate,
  type ResultHierarchyNode,
} from '../model'

const props = defineProps<{
  node: ResultHierarchyNode
  replayCandidatesByGroupId: Record<string, ReplayCandidate>
  quickReplayCandidateId: string | null
}>()

const emit = defineEmits<{
  (event: 'launch-replay', candidate: ReplayCandidate): void
}>()

function tagClass(color: HeaderTagSpec['color']) {
  if (color === 'success') return 'success'
  if (color === 'warning') return 'warn'
  if (color === 'error') return 'danger'
  if (color === 'blue') return 'info'
  if (color === 'cyan') return 'info'
  if (color === 'orange' || color === 'volcano') return 'warn'
  return 'muted'
}

function replayCandidateFor(nodeId: string) {
  return props.replayCandidatesByGroupId[nodeId] ?? null
}

function emitLaunchReplay(candidate: ReplayCandidate) {
  emit('launch-replay', candidate)
}

const hasInlineContent = computed(
  () =>
    !!props.node.summarySection ||
    !!props.node.inlineExecutionReports?.length ||
    props.node.children.length > 0,
)
</script>

<template>
  <ResultSectionView v-if="props.node.kind === 'section' && props.node.section" :section="props.node.section" />

  <ExecutionReportView
    v-else-if="props.node.kind === 'execution_report' && props.node.executionReport"
    :report="props.node.executionReport"
  />

  <div v-else class="details-stack hierarchy-group-content">
    <div v-if="props.node.summarySection" class="pass-summary-block">
      <ResultSectionView :section="props.node.summarySection" />
    </div>

    <div v-if="props.node.children.length" class="details-stack">
      <details
        v-for="child in props.node.children"
        :key="child.id"
        class="details-block result-tree-node"
      >
        <summary>
          <div class="details-summary-body">
            <strong>{{ child.title }}</strong>
            <div class="button-row">
              <div class="chip-row">
                <span
                  v-for="tag in nodeHeaderTags(child)"
                  :key="`${child.id}-${tag.key}`"
                  class="chip"
                  :class="tagClass(tag.color)"
                >
                  {{ tag.label }}
                </span>
              </div>
              <button
                v-if="replayCandidateFor(child.id)"
                class="tool-button compact-button"
                :disabled="quickReplayCandidateId === replayCandidateFor(child.id)?.id"
                @click.stop.prevent="emitLaunchReplay(replayCandidateFor(child.id)!)"
              >
                {{ quickReplayCandidateId === replayCandidateFor(child.id)?.id ? '启动中…' : 'Replay' }}
              </button>
            </div>
          </div>
        </summary>
        <div class="details-content">
          <ResultTreeNode
            :node="child"
            :replay-candidates-by-group-id="props.replayCandidatesByGroupId"
            :quick-replay-candidate-id="props.quickReplayCandidateId"
            @launch-replay="emitLaunchReplay"
          />
        </div>
      </details>
    </div>

    <div v-if="props.node.inlineExecutionReports?.length" class="details-stack">
      <article
        v-for="report in props.node.inlineExecutionReports"
        :key="report.id"
        class="panel nested-panel"
      >
        <header class="panel-head">
          <div class="details-summary-body">
            <strong>{{ report.core_id }}</strong>
            <div class="chip-row">
              <span
                v-for="tag in executionReportHeaderTags(report)"
                :key="`${report.id}-${tag.key}`"
                class="chip"
                :class="tagClass(tag.color)"
              >
                {{ tag.label }}
              </span>
            </div>
          </div>
        </header>
        <ExecutionReportView :report="report" />
      </article>
    </div>

    <div v-if="!hasInlineContent" class="empty-box">这一层目前没有结果内容</div>
  </div>
</template>
