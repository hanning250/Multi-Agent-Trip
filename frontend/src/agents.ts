/** Shared labels for supervisor assignees (Header + experts). */

export const ASSIGNEE_LABELS: Record<string, string> = {
  header: '任务规划',
  preference: '偏好解读',
  traffic_weather: '交通天气',
  itinerary: '行程策划',
  writer: '生成建议',
  ask_user: '等待补充',
};

export function assigneeLabel(assignee?: string | null): string {
  const key = (assignee || '').trim();
  if (!key) return '专家';
  return ASSIGNEE_LABELS[key] || key;
}

export function statusLabelForAssignee(assignee?: string | null): string {
  const label = assigneeLabel(assignee);
  if (!assignee || assignee === 'writer') return `${label}生成中…`;
  if (assignee === 'ask_user') return '需要您补充信息';
  return `${label}处理中…`;
}
