import type { ConversationSummary } from '../api/conversation';

const shortSessionName = (sessionId: string) => {
  if (sessionId.length <= 22) return sessionId;
  return `${sessionId.slice(0, 18)}...`;
};

const formatRelativeTime = (iso: string) => {
  const diff = Date.now() - new Date(iso).getTime();
  const minute = 60 * 1000;
  const hour = 60 * minute;
  const day = 24 * hour;
  if (diff < minute) return '刚刚';
  if (diff < hour) return `${Math.floor(diff / minute)}分钟前`;
  if (diff < day) return `${Math.floor(diff / hour)}小时前`;
  if (diff < 7 * day) return `${Math.floor(diff / day)}天前`;
  const date = new Date(iso);
  return `${date.getMonth() + 1}-${date.getDate()}`;
};

type ConversationSidebarProps = {
  activeSessionId: string;
  conversations: ConversationSummary[];
  isLoading: boolean;
  onRefresh: () => void;
  onSelect: (sessionId: string) => void;
  onDelete: (sessionId: string) => void;
};

export function ConversationSidebar({
  activeSessionId,
  conversations,
  isLoading,
  onRefresh,
  onSelect,
  onDelete,
}: ConversationSidebarProps) {
  return (
    <aside className="conversation-sidebar">
      <header className="conversation-sidebar__header">
        <span>历史对话</span>
        <button type="button" onClick={onRefresh} disabled={isLoading}>
          {isLoading ? '刷新中' : '刷新'}
        </button>
      </header>

      <div className="conversation-list">
        {conversations.length === 0 ? (
          <div className="conversation-empty">暂无历史会话</div>
        ) : (
          conversations.map((conversation) => (
            <div
              key={conversation.session_id}
              className={
                conversation.session_id === activeSessionId
                  ? 'conversation-item conversation-item--active'
                  : 'conversation-item'
              }
            >
              <button
                type="button"
                className="conversation-item__main"
                title={conversation.session_id}
                onClick={() => onSelect(conversation.session_id)}
              >
                <span className="conversation-item__icon">☏</span>
                <span className="conversation-item__content">
                  <span className="conversation-item__title">
                    {shortSessionName(conversation.title || conversation.session_id)}
                  </span>
                  <span className="conversation-item__meta">
                    <span>{formatRelativeTime(conversation.updated_at)}</span>
                    <span className="conversation-item__dot">·</span>
                    <span>{conversation.message_count} 条</span>
                  </span>
                </span>
              </button>
              <button
                type="button"
                className="conversation-item__delete"
                aria-label="删除历史会话"
                onClick={() => onDelete(conversation.session_id)}
              >
                ×
              </button>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}