import type { CapabilityItem, EvidenceItem, TimelineStep, ToolStatusItem, UsedMemoryItem } from '../types';

export type StreamEvent =
  | { event: 'start'; data: { session_id?: string | null; user_id?: string | null } }
  | { event: 'timeline_step'; data: TimelineStep }
  | { event: 'memories_used'; data: { items: UsedMemoryItem[] } }
  | { event: 'tool_status'; data: ToolStatusItem }
  | { event: 'token'; data: { content: string } }
  | {
      event: 'explain_done';
      data: {
        capabilities: CapabilityItem[];
        evidence: EvidenceItem[];
        timeline: TimelineStep[];
        memories_used: UsedMemoryItem[];
      };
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

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

const parseSseBlock = (block: string): StreamEvent | null => {
  const eventLine = block.split('\n').find((line) => line.startsWith('event: '));
  const dataLine = block.split('\n').find((line) => line.startsWith('data: '));

  if (!eventLine || !dataLine) {
    return null;
  }

  const event = eventLine.replace('event: ', '').trim() as StreamEvent['event'];
  const data = JSON.parse(dataLine.replace('data: ', ''));

  if (event === 'start') return { event, data };
  if (event === 'timeline_step') return { event, data };
  if (event === 'memories_used') return { event, data };
  if (event === 'tool_status') return { event, data };
  if (event === 'token') return { event, data };
  if (event === 'explain_done') return { event, data };
  if (event === 'done') return { event, data };
  if (event === 'error') return { event, data };

  return null;
};

export async function streamChat(
  message: string,
  sessionId: string,
  onEvent: (event: StreamEvent) => void,
  userId?: string,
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
  });

  if (!response.ok || !response.body) {
    throw new Error(`请求失败：${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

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
}
