export type ChatRole = 'user' | 'assistant';
export type ChatStatus = 'idle' | 'connecting' | 'streaming' | 'error';

export type ChatMessage = {
  id: string;
  role: ChatRole;
  content: string;
};