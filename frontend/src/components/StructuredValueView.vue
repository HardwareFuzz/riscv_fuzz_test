<script setup lang="ts">
import {
  formatStructuredScalar,
  structuredArrayItemLabel,
  type JsonValue,
} from '../model'

const props = withDefaults(
  defineProps<{
    value: JsonValue
    depth?: number
  }>(),
  {
    depth: 0,
  },
)

function isScalarArray(value: JsonValue[]) {
  return value.every(
    (entry) =>
      entry === null ||
      typeof entry === 'string' ||
      typeof entry === 'number' ||
      typeof entry === 'boolean',
  )
}

function objectEntries(value: Record<string, JsonValue>) {
  return Object.entries(value).filter(([, nestedValue]) => nestedValue !== undefined)
}
</script>

<template>
  <span v-if="props.value === null || props.value === undefined" class="structured-muted">—</span>
  <span v-else-if="typeof props.value === 'boolean'" class="chip" :class="props.value ? 'success' : 'muted'">
    {{ props.value ? '是' : '否' }}
  </span>
  <span v-else-if="typeof props.value === 'string'">
    {{ props.value.trim() ? props.value : '—' }}
  </span>
  <span v-else-if="typeof props.value === 'number'">
    {{ props.value }}
  </span>
  <div v-else-if="Array.isArray(props.value)" class="structured-array">
    <div v-if="props.value.length === 0" class="structured-muted">暂无条目</div>
    <div v-else-if="isScalarArray(props.value)" class="structured-chip-list">
      <span
        v-for="(entry, index) in props.value"
        :key="`${props.depth}-scalar-${index}`"
        class="chip muted"
      >
        {{ formatStructuredScalar(entry) }}
      </span>
    </div>
    <div v-else class="structured-array-objects">
      <details
        v-for="(entry, index) in props.value"
        :key="`${props.depth}-item-${index}`"
        class="details-block nested-details"
      >
        <summary>
          <strong>{{ structuredArrayItemLabel(entry, index) }}</strong>
        </summary>
        <div class="details-content">
          <StructuredValueView :value="entry" :depth="props.depth + 1" />
        </div>
      </details>
    </div>
  </div>
  <div v-else class="structured-block">
    <div
      v-for="[key, nestedValue] in objectEntries(props.value)"
      :key="`${props.depth}-${key}`"
      class="structured-row"
    >
      <div class="structured-key">{{ key }}</div>
      <div class="structured-value">
        <StructuredValueView :value="nestedValue" :depth="props.depth + 1" />
      </div>
    </div>
  </div>
</template>
