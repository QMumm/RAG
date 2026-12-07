import type { ChatEntry } from './conversationSession';

export type ConversationTurn = { question: string; answer: string };

const maxTurns = 3;
const maxQuestionCharacters = 4000;
const maxAnswerCharacters = 8000;
const maxHistoryCharacters = 12000;
const characters = (value: string) => Array.from(value).length;

/** Validate and copy the transport fields, also used by the session whitelist. */
export function validateConversationHistory(value: unknown): ConversationTurn[] {
  if (!Array.isArray(value) || value.length > maxTurns) throw new Error('Invalid conversation history');
  let total = 0;
  return value.map((item: unknown) => {
    if (item === null || typeof item !== 'object' || Array.isArray(item)) throw new Error('Invalid conversation turn');
    const { question, answer } = item as Record<string, unknown>;
    if (typeof question !== 'string' || !question.trim() || typeof answer !== 'string' || !answer.trim()) throw new Error('Invalid conversation text');
    const questionLength = characters(question);
    const answerLength = characters(answer);
    total += questionLength + answerLength;
    if (questionLength > maxQuestionCharacters || answerLength > maxAnswerCharacters || total > maxHistoryCharacters) throw new Error('Conversation history exceeds budget');
    return { question, answer };
  });
}

function sameScope(left: string[] | undefined, right: string[] | undefined): boolean {
  const a = new Set(left);
  const b = new Set(right);
  return a.size === b.size && [...a].every((id) => b.has(id));
}

/** Walk backwards from the next question; never resurrect context across a scope change. */
export function selectConversationHistory(entries: ChatEntry[], documentIds?: string[]): { history: ConversationTurn[]; limited: boolean; unavailable: boolean } {
  const history: ConversationTurn[] = [];
  let total = 0;
  let limited = false;
  let unavailable = false;
  for (let index = entries.length - 1; index >= 0 && history.length < maxTurns; index -= 1) {
    const entry = entries[index];
    if (!sameScope(entry.documentIds, documentIds)) break;
    if (entry.status !== 'complete') continue;
    if (!entry.result?.answer.trim() || !entry.result.sources.length) {
      unavailable = true;
      break;
    }
    const questionLength = characters(entry.question);
    const answerLength = characters(entry.result.answer);
    if (!entry.question.trim() || questionLength > maxQuestionCharacters || answerLength > maxAnswerCharacters || total + questionLength + answerLength > maxHistoryCharacters) {
      limited = true;
      break;
    }
    total += questionLength + answerLength;
    history.unshift({ question: entry.question, answer: entry.result.answer });
  }
  return { history, limited, unavailable };
}
