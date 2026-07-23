import type { ChatMessage } from '../types';

export type ConversationSummary = {
  session_id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
};

export type ConversationDetail = {
  session_id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: Array<ChatMessage & { created_at: string }>;
};

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL ?? '';

export async function listConversations(userId: string): Promise<ConversationSummary[]> {
  const response = await fetch(
    `${API_BASE_URL}/api/conversations?user_id=${encodeURIComponent(userId)}`,
  );

  if (!response.ok) {
    throw new Error(`获取历史会话失败：${response.status}`);
  }

  return response.json();
}

export async function getConversation(
  sessionId: string,
  userId: string,
): Promise<ConversationDetail> {
  const response = await fetch(
    `${API_BASE_URL}/api/conversations/${encodeURIComponent(sessionId)}?user_id=${encodeURIComponent(userId)}`,
  );

  if (!response.ok) {
    throw new Error(`获取会话详情失败：${response.status}`);
  }

  return response.json();
}

export async function deleteConversation(sessionId: string, userId: string): Promise<boolean> {
  const response = await fetch(
    `${API_BASE_URL}/api/conversations/${encodeURIComponent(sessionId)}?user_id=${encodeURIComponent(userId)}`,
    { method: 'DELETE' },
  );

  if (!response.ok) {
    throw new Error(`删除历史会话失败：${response.status}`);
  }

  const result = (await response.json()) as { deleted: boolean };
  return result.deleted;
}