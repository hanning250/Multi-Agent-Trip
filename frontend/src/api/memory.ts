import type { UsedMemoryItem } from '../types';

export type MemoryItem = UsedMemoryItem & {
  user_id: string;
  scope: string;
  source: string;
  created_at: string;
  updated_at: string;
  expires_at?: string | null;
  memory_key?: string | null;
  status: 'active' | 'paused' | 'archived';
  lifecycle: 'long_term' | 'temporary' | 'single_trip';
  last_used_at?: string | null;
  write_policy: 'auto' | 'confirm' | 'skip';
  metadata: Record<string, unknown>;
};

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

export async function pauseMemory(memoryId: string): Promise<MemoryItem> {
  const response = await fetch(`${API_BASE_URL}/api/memory/${encodeURIComponent(memoryId)}`, {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ status: 'paused' }),
  });

  if (!response.ok) {
    throw new Error(`暂停偏好失败：${response.status}`);
  }

  return response.json();
}

export async function updateMemoryContent(memoryId: string, content: string): Promise<MemoryItem> {
  const response = await fetch(`${API_BASE_URL}/api/memory/${encodeURIComponent(memoryId)}`, {
    method: 'PATCH',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ content }),
  });

  if (!response.ok) {
    throw new Error(`修改偏好失败：${response.status}`);
  }

  return response.json();
}