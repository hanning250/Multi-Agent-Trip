import { FormEvent, useEffect, useRef, useState } from 'react';

type ChatInputProps = {
  disabled: boolean;
  onSubmit: (message: string) => void;
};

export function ChatInput({ disabled, onSubmit }: ChatInputProps) {
  const [value, setValue] = useState('');
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    textareaRef.current?.focus();
  }, []);

  useEffect(() => {
    const textarea = textareaRef.current;
    if (!textarea) return;
    textarea.style.height = 'auto';
    textarea.style.height = `${textarea.scrollHeight}px`;
  }, [value]);

  const handleSubmit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    const message = value.trim();
    if (!message || disabled) return;

    onSubmit(message);
    setValue('');
  };

  return (
    <form className="chat-input" onSubmit={handleSubmit}>
      <textarea
        ref={textareaRef}
        value={value}
        disabled={disabled}
        rows={1}
        placeholder={
          disabled
            ? '专家协作中，请稍候…'
            : '输入目的地或问题，如：杭州明天天气怎么样'
        }
        onChange={(event) => setValue(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey) {
            event.preventDefault();
            event.currentTarget.form?.requestSubmit();
          }
        }}
      />
      <button type="submit" disabled={disabled || !value.trim()}>
        {disabled ? '规划中' : '发送'}
      </button>
    </form>
  );
}
