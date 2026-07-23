import { useEffect, useState } from 'react';
import { streamChat } from './api/chat';
import {
  deleteConversation,
  getConversation,
  listConversations,
  type ConversationSummary,
} from './api/conversation';
import { ChatInput } from './components/ChatInput';
import { ChatWindow } from './components/ChatWindow';
import { ConversationSidebar } from './components/ConversationSidebar';
import { pauseMemory, updateMemoryContent } from './api/memory';
import type { ChatMessage, ChatStatus, ExplainState, ToolStatusItem, UsedMemoryItem } from './types';

const SESSION_STORAGE_KEY = 'travel-agent-session-id';
const USER_ID = 'local-user';
const createMessageId = () => crypto.randomUUID();
const createSessionId = () => `session-${Date.now()}-${crypto.randomUUID().slice(0, 8)}`;
const nowISO = () => new Date().toISOString();

const getStoredSessionId = () => {
  const storedSessionId = localStorage.getItem(SESSION_STORAGE_KEY);
  if (storedSessionId) return storedSessionId;

  const nextSessionId = createSessionId();
  localStorage.setItem(SESSION_STORAGE_KEY, nextSessionId);
  return nextSessionId;
};

export default function App() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [chatStatus, setChatStatus] = useState<ChatStatus>('idle');
  const [error, setError] = useState<string | null>(null);
  const [memoryNotice, setMemoryNotice] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState(getStoredSessionId);
  const [conversations, setConversations] = useState<ConversationSummary[]>([]);
  const [isLoadingConversations, setIsLoadingConversations] = useState(false);

  const isBusy = chatStatus === 'connecting' || chatStatus === 'streaming';

  useEffect(() => {
    if (!error) return;
    const timer = window.setTimeout(() => setError(null), 4000);
    return () => window.clearTimeout(timer);
  }, [error]);

  useEffect(() => {
    if (!memoryNotice) return;
    const timer = window.setTimeout(() => setMemoryNotice(null), 3000);
    return () => window.clearTimeout(timer);
  }, [memoryNotice]);

  const refreshConversations = async () => {
    setIsLoadingConversations(true);
    try {
      const nextConversations = await listConversations(USER_ID);
      setConversations(nextConversations);
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '获取历史会话失败';
      setError(message);
    } finally {
      setIsLoadingConversations(false);
    }
  };

  useEffect(() => {
    void refreshConversations();
  }, []);

  const appendAssistantContent = (messageId: string, content: string) => {
    setMessages((current) =>
      current.map((message) =>
        message.id === messageId
          ? { ...message, content: message.content + content }
          : message,
      ),
    );
  };

  const updateAssistantMessage = (
    messageId: string,
    updater: (message: ChatMessage) => ChatMessage,
  ) => {
    setMessages((current) =>
      current.map((message) => (message.id === messageId ? updater(message) : message)),
    );
  };

  const mergeToolStatus = (messageId: string, item: ToolStatusItem) => {
    updateAssistantMessage(messageId, (message) => {
      const currentStatuses = message.tool_statuses ?? [];
      const exists = currentStatuses.some((status) => status.tool_name === item.tool_name);
      return {
        ...message,
        tool_statuses: exists
          ? currentStatuses.map((status) => (status.tool_name === item.tool_name ? item : status))
          : [...currentStatuses, item],
      };
    });
  };

  const mergeExplainState = (messageId: string, explain: ExplainState) => {
    updateAssistantMessage(messageId, (message) => ({
      ...message,
      explain,
    }));
  };

  const markMemoryCorrection = (
    messageId: string,
    memoryId: string,
    correction: UsedMemoryItem['correction'],
  ) => {
    updateAssistantMessage(messageId, (message) => ({
      ...message,
      explain: message.explain
        ? {
            ...message.explain,
            memories_used: message.explain.memories_used.map((memory) =>
              memory.id === memoryId ? { ...memory, correction } : memory,
            ),
          }
        : message.explain,
    }));
  };

  const ignoreMemoryOnce = (messageId: string, memoryId: string) => {
    markMemoryCorrection(messageId, memoryId, 'ignored_once');
    setMemoryNotice('已在本次回答中标记该偏好不适用');
  };

  const pauseMemoryForFuture = async (messageId: string, memoryId: string) => {
    try {
      await pauseMemory(memoryId);
      markMemoryCorrection(messageId, memoryId, 'paused');
      setMemoryNotice('以后将不再自动使用这条偏好');
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '暂停偏好失败';
      setError(message);
    }
  };

  const editMemory = async (messageId: string, memory: UsedMemoryItem) => {
    const nextContent = window.prompt('修改这条偏好', memory.content)?.trim();
    if (!nextContent || nextContent === memory.content) return;

    try {
      await updateMemoryContent(memory.id, nextContent);
      updateAssistantMessage(messageId, (message) => ({
        ...message,
        explain: message.explain
          ? {
              ...message.explain,
              memories_used: message.explain.memories_used.map((item) =>
                item.id === memory.id ? { ...item, content: nextContent } : item,
              ),
              evidence: message.explain.evidence.map((item) =>
                item.id === `memory-${memory.id}` ? { ...item, content: nextContent } : item,
              ),
            }
          : message.explain,
      }));
      setMemoryNotice('偏好已修改');
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '修改偏好失败';
      setError(message);
    }
  };

  const startNewSession = () => {
    const nextSessionId = createSessionId();
    localStorage.setItem(SESSION_STORAGE_KEY, nextSessionId);
    setSessionId(nextSessionId);
    setMessages([]);
    setError(null);
    setMemoryNotice(null);
    setChatStatus('idle');
  };

  const selectConversation = async (nextSessionId: string) => {
    if (isBusy) return;

    try {
      const conversation = await getConversation(nextSessionId, USER_ID);
      localStorage.setItem(SESSION_STORAGE_KEY, conversation.session_id);
      setSessionId(conversation.session_id);
      setMessages(
        conversation.messages.map((message) => ({
          id: message.id,
          role: message.role,
          content: message.content,
          created_at: message.created_at,
        })),
      );
      setError(null);
      setMemoryNotice(null);
      setChatStatus('idle');
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '恢复历史会话失败';
      setError(message);
    }
  };

  const removeConversation = async (targetSessionId: string) => {
    if (isBusy) return;

    try {
      const deleted = await deleteConversation(targetSessionId, USER_ID);
      if (deleted) {
        setConversations((current) =>
          current.filter((conversation) => conversation.session_id !== targetSessionId),
        );

        if (targetSessionId === sessionId) {
          startNewSession();
        }
      }
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '删除历史会话失败';
      setError(message);
    }
  };

  const handleSubmit = async (content: string) => {
    const createdAt = nowISO();
    const userMessage: ChatMessage = {
      id: createMessageId(),
      role: 'user',
      content,
      created_at: createdAt,
    };
    const assistantMessage: ChatMessage = {
      id: createMessageId(),
      role: 'assistant',
      content: '',
      created_at: createdAt,
    };

    setError(null);
    setMemoryNotice(null);
    setChatStatus('connecting');
    setMessages((current) => [...current, userMessage, assistantMessage]);

    try {
      await streamChat(
        content,
        sessionId,
        (event) => {
          if (event.event === 'start') {
            setChatStatus('streaming');
          }

          if (event.event === 'token') {
            setChatStatus('streaming');
            appendAssistantContent(assistantMessage.id, event.data.content);
          }

          if (event.event === 'tool_status') {
            setChatStatus('streaming');
            mergeToolStatus(assistantMessage.id, event.data);
          }

          if (event.event === 'explain_done') {
            mergeExplainState(assistantMessage.id, event.data);
          }

          if (event.event === 'done') {
            const storedCount = event.data.stored_memory_count ?? 0;
            if (storedCount > 0) {
              setMemoryNotice(`已更新 ${storedCount} 条长期记忆`);
            }
            void refreshConversations();
          }

          if (event.event === 'error') {
            setChatStatus('error');
            setError(event.data.message);
            appendAssistantContent(assistantMessage.id, event.data.message);
          }
        },
        USER_ID,
      );
    } catch (exc) {
      const message = exc instanceof Error ? exc.message : '请求失败';
      setChatStatus('error');
      setError(message);
      appendAssistantContent(assistantMessage.id, `\n${message}`);
    } finally {
      setChatStatus((current) => (current === 'error' ? 'error' : 'idle'));
    }
  };

  return (
    <main className="shell shell--with-sidebar">
      <ConversationSidebar
        activeSessionId={sessionId}
        conversations={conversations}
        isLoading={isLoadingConversations}
        onDelete={removeConversation}
        onRefresh={() => void refreshConversations()}
        onSelect={selectConversation}
      />
      <section className="hero-panel">
        <p className="eyebrow">LangGraph · RAG · FastAPI</p>
        <h1>畅游中国</h1>
        <p className="hero-copy">
          智能旅游规划助手，为您推荐国内热门景点，提供详细攻略、美食推荐和安全指南。让每一次旅行都充满惊喜。
        </p>
        <div className="status-card">
          <span className="status-dot" />
          <div>
            <strong>智能推荐引擎</strong>
            <small>基于知识库实时检索，提供精准建议</small>
          </div>
        </div>
      </section>

      <section className="chat-panel">
        <header className="chat-header">
          <div className="header-left">
            <div className="header-icon">旅</div>
            <div>
              <span>AI 助手</span>
              <h2>旅游规划顾问</h2>
            </div>
          </div>
          <div className="header-actions">
            <div className="session-chip">
              <span>SESSION</span>
              <code>{sessionId.slice(0, 8)}</code>
            </div>
            <button type="button" className="ghost-button" disabled={isBusy} onClick={startNewSession}>
              新建会话
            </button>
          </div>
        </header>

        <ChatWindow
          messages={messages}
          status={chatStatus}
          onIgnoreMemoryOnce={ignoreMemoryOnce}
          onPauseMemory={(messageId, memoryId) => void pauseMemoryForFuture(messageId, memoryId)}
          onEditMemory={(messageId, memory) => void editMemory(messageId, memory)}
        />

        {memoryNotice && <div className="memory-notice">{memoryNotice}</div>}
        {error && <div className="error-banner">{error}</div>}

        <ChatInput disabled={isBusy} onSubmit={handleSubmit} />
      </section>
    </main>
  );
}
