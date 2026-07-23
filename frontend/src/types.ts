export type ChatRole = 'user' | 'assistant';
export type ChatStatus = 'idle' | 'connecting' | 'streaming' | 'error';

export type ToolStatus = 'running' | 'done' | 'error';

export type CapabilityItem = {
  id: string;
  label: string;
  detail: string;
};

export type EvidenceItem = {
  id: string;
  label: string;
  content: string;
};

export type TimelineStep = {
  id: string;
  title: string;
  detail: string;
  status: 'running' | 'done' | 'pending';
};

export type UsedMemoryItem = {
  id: string;
  type: string;
  type_label: string;
  content: string;
  confidence: number;
  correction?: 'ignored_once' | 'paused';
};

export type ExplainState = {
  capabilities: CapabilityItem[];
  evidence: EvidenceItem[];
  timeline: TimelineStep[];
  memories_used: UsedMemoryItem[];
};

export type ToolStatusItem = {
  tool_name: string;
  label: string;
  action: string;
  status: ToolStatus;
  summary?: string;
};

export type ChatMessage = {
  id: string;
  role: ChatRole;
  content: string;
  created_at: string;
  explain?: ExplainState;
  tool_statuses?: ToolStatusItem[];
};
