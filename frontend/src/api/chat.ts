import type { CapabilityItem, EvidenceItem, TimelineStep, ToolStatusItem, UsedMemoryItem } from '../types';

export type PlanStep = {
  id?: string;
  assignee?: string;
  goal?: string;
  status?: string;
};

export type StreamEvent =
  | { event: 'start'; data: { session_id?: string | null; user_id?: string | null } }
  | { event: 'tool_status'; data: ToolStatusItem }
  | { event: 'token'; data: { content: string } }
  | { event: 'supervisor_plan'; data: { plan_steps?: PlanStep[] } }
  | {
      event: 'agent_dispatch';
      data: { assignee?: string; step_id?: string; goal?: string };
    }
  | {
      event: 'agent_done';
      data: { assignee?: string; summary?: string; explain?: ExplainDoneData };
    }
  | { event: 'ask_user'; data: { question?: string } }
  | {
      event: 'explain_done';
      data: ExplainDoneData;
    }
  | {
      event: 'done';
      data: {
        session_id?: string | null;
        user_id?: string | null;
        stored_memory_count?: number;
      };
    }
  | { event: 'error'; data: { message: string } };

type ExplainDoneData = {
  capabilities: CapabilityItem[];
  evidence: EvidenceItem[];
  timeline: TimelineStep[];
  memories_used: UsedMemoryItem[];
};

const KNOWN_EVENTS = new Set([
  'start',
  'token',
  'tool_status',
  'supervisor_plan',
  'agent_dispatch',
  'agent_done',
  'ask_user',
  'explain_done',
  'done',
  'error',
]);

const parseSseBlock = (block: string): StreamEvent | null => {
  const eventLine = block.split('\n').find((line) => line.startsWith('event: '));
  const dataLine = block.split('\n').find((line) => line.startsWith('data: '));

  if (!eventLine || !dataLine) {
    return null;
  }

  const event = eventLine.replace('event: ', '').trim();
  if (!KNOWN_EVENTS.has(event)) {
    return null;
  }

  let data: unknown;
  try {
    data = JSON.parse(dataLine.replace('data: ', ''));
  } catch {
    return null;
  }

  return { event, data } as StreamEvent;
};

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

export async function streamChat(
  message: string,
  sessionId: string,
  onEvent: (event: StreamEvent) => void,
  userId?: string,
  signal?: AbortSignal,
): Promise<void> {
  const response = await fetch(`${API_BASE_URL}/api/chat/stream`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      message,
      session_id: sessionId,
      user_id: userId,
    }),
    signal,
  });

  if (!response.ok || !response.body) {
    throw new Error(`请求失败：${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split('\n\n');
      buffer = blocks.pop() ?? '';

      for (const block of blocks) {
        const event = parseSseBlock(block.trim());
        if (event) {
          onEvent(event);
        }
      }
    }

    if (buffer.trim()) {
      const event = parseSseBlock(buffer.trim());
      if (event) {
        onEvent(event);
      }
    }
  } finally {
    reader.releaseLock();
  }
}
