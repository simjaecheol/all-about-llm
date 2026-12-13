import { llmTrack } from './tracks/llm.js';
import { trainingTrack } from './tracks/training.js';
import { inferenceTrack } from './tracks/inference.js';
import { ragTrack } from './tracks/rag.js';
import { agentTrack } from './tracks/agent.js';
import { multimodalTrack } from './tracks/multimodal.js';
import { opsTrack } from './tracks/ops.js';

export const TRACKS = [
  llmTrack,
  trainingTrack,
  inferenceTrack,
  ragTrack,
  agentTrack,
  multimodalTrack,
  opsTrack,
];

export const ROLES = [
  { id: 'all', label: '전체 보기 (7개 트랙)', desc: 'LLM 기초부터 프로덕션 운영까지 전체 로드맵', tracks: null },
  { id: 'app', label: 'AI 앱 · 에이전트 개발자', desc: '추천 경로: LLM 기초 → 컨텍스트 & RAG → 에이전트 → 평가·관측·보안', tracks: ['llm', 'rag', 'agent', 'ops'] },
  { id: 'serving', label: '서빙 · 최적화 엔지니어', desc: '추천 경로: LLM 기초 → 추론 & 최적화 → 평가·관측·보안', tracks: ['llm', 'inference', 'ops'] },
  { id: 'research', label: '모델 연구원 · 학습 엔지니어', desc: '추천 경로: LLM 기초 → 학습 & 추론 → 추론 & 최적화 → 멀티모달', tracks: ['llm', 'training', 'inference', 'multimodal', 'ops'] },
];

export const ALL_TOPICS = TRACKS.flatMap((track) =>
  track.topics.map((topic) => ({ track, topic }))
);

export function getTopicContext(trackId, topicId) {
  const track = TRACKS.find((t) => t.id === trackId);
  if (!track) return null;
  const topic = track.topics.find((tp) => tp.id === topicId);
  if (!topic) return null;
  return { track, topic };
}

export function getTopicById(ref) {
  const [trackId, topicId] = String(ref || '').split('/');
  return getTopicContext(trackId, topicId);
}

export function getAdjacentTopics(trackId, topicId) {
  const idx = ALL_TOPICS.findIndex((item) => item.track.id === trackId && item.topic.id === topicId);
  if (idx < 0) return { prev: null, next: null };
  return {
    prev: idx > 0 ? ALL_TOPICS[idx - 1] : null,
    next: idx < ALL_TOPICS.length - 1 ? ALL_TOPICS[idx + 1] : null,
  };
}
