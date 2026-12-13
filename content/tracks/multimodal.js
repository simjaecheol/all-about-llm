export const multimodalTrack = {
  id: 'multimodal',
  num: '06',
  title: '멀티모달 (Multimodal)',
  shortTitle: '멀티모달',
  description: '텍스트·이미지·비디오·오디오·로봇 액션을 하나의 토큰·임베딩 공간에서 통합 처리하는 아키텍처',
  topics: [
    {
      id: 'multimodal',
      title: '통합 멀티모달 아키텍처 (VLM · ALM · Omni · VLA)',
      subtitle: '모달리티 인코더 + 프로젝션 정렬에서 네이티브 통합 Omni 백본으로의 흐름',
      mode: 'flow',
      keywords: ['multimodal', 'vlm', 'alm', 'lmm', 'omni', 'vla', 'vit', 'speech-to-speech', '멀티모달'],
      flow: {
        viewBox: '0 0 960 370',
        nodes: [
          { id: 'txt', x: 20, y: 35, w: 165, h: 78, tag: 'TEXT', title: 'Text Tokenizer', sub: '서브워드 토큰 ID', accent: 'cyan' },
          { id: 'vis', x: 20, y: 140, w: 165, h: 78, tag: 'VISION (VLM)', title: 'ViT / Patch Encoder', sub: '이미지·영상 패치 벡터', accent: 'indigo' },
          { id: 'aud', x: 20, y: 245, w: 165, h: 78, tag: 'AUDIO (ALM)', title: 'Audio Codec Token', sub: '음성·억양·감정 인코딩', accent: 'amber' },
          { id: 'proj', x: 245, y: 140, w: 180, h: 90, tag: 'ALIGNMENT BRIDGE', title: 'Projection / Adapter', sub: '공통 임베딩 공간 정렬', accent: 'emerald' },
          { id: 'omni', x: 485, y: 132, w: 205, h: 106, tag: 'UNIFIED TRANSFORMER', title: 'LMM / Omni Backbone', sub: 'Cross-Modal Self-Attention\n(Early Native Fusion)', accent: 'cyan' },
          { id: 'out1', x: 750, y: 45, w: 185, h: 78, tag: 'TEXT / VOICE', title: '실시간 대화 · S2S', sub: 'sub-200ms 감정 음성 응답', accent: 'emerald' },
          { id: 'out2', x: 750, y: 145, w: 185, h: 78, tag: 'VISION GEN', title: '이미지 · 문서 추론', sub: '차트·UI·영상 분석/생성', accent: 'indigo' },
          { id: 'out3', x: 750, y: 245, w: 185, h: 78, tag: 'EMBODIED (VLA)', title: '로봇 제어 액션', sub: '시각+언어 → 관절 제어', accent: 'amber' },
        ],
        edges: [
          { id: 'e1', from: 'txt', to: 'omni', label: '텍스트 토큰' },
          { id: 'e2', from: 'vis', to: 'proj' },
          { id: 'e3', from: 'aud', to: 'proj' },
          { id: 'e4', from: 'proj', to: 'omni', label: '정렬된 멀티모달 토큰' },
          { id: 'e5', from: 'omni', to: 'out1' },
          { id: 'e6', from: 'omni', to: 'out2' },
          { id: 'e7', from: 'omni', to: 'out3' },
        ],
        steps: [
          { title: '1. 이종 모달리티의 토큰화·인코딩', desc: '이미지는 ViT 패치 벡터로, 오디오는 신경망 코덱(Codec) 토큰으로 변환해 텍스트와 함께 처리할 준비를 합니다.', activeNodes: ['txt', 'vis', 'aud'], activeEdges: ['e1', 'e2', 'e3'] },
          { title: '2. 정렬 계층 (Projection / Early Fusion)', desc: 'VLM에서는 경량 Projector(MLP/Q-Former)가 시각 벡터를 LLM 차원에 투영하며, 최신 네이티브 Omni 모델은 초기 단계부터 단일 토큰 공간으로 공동 학습합니다.', activeNodes: ['proj'], activeEdges: ['e2', 'e3', 'e4'] },
          { title: '3. Unified Transformer 크로스모달 추론', desc: '단일 Self-Attention 공간 안에서 텍스트·이미지·음성 토큰이 서로를 직접 참조하며 복합 추론을 수행합니다.', activeNodes: ['omni'], activeEdges: ['e1', 'e4'] },
          { title: '4. 텍스트·실시간 음성(S2S)·로봇 액션(VLA) 출력', desc: '중간 STT/TTS 없이 음성을 바로 이해·생성(ALM)하고, 나아가 시각+언어 지시를 물리적 로봇 제어 명령(VLA)으로 출력합니다.', activeNodes: ['out1', 'out2', 'out3'], activeEdges: ['e5', 'e6', 'e7'] },
        ],
      },
      drawer: {
        summary: '멀티모달 AI는 개별 모델 직렬 연결(STT→LLM→TTS)에서 벗어나, 모든 감각 데이터를 하나의 Transformer 토큰 시퀀스로 처리하는 Native Omni 아키텍처로 진화했습니다.',
        table: {
          title: '멀티모달 모델 분류',
          headers: ['유형', '입출력', '대표 활용'],
          rows: [
            ['VLM', '이미지/영상 + 텍스트 → 텍스트', '문서·차트 파싱, UI 분석, VQA'],
            ['ALM', '음성 ↔ 음성 (End-to-End)', '초저지연 감정 인식 보이스 에이전트'],
            ['LMM / Omni', '복합 모달리티 통합 처리', '장편 영상 분석, 실시간 화면 공유 어시스턴트'],
            ['VLA / LVA', '시각 + 언어 → 물리 액션', '휴머노이드·로보틱스 제어(Embodied AI)'],
          ],
        },
        tip: '고해상도 이미지는 수백~수천 토큰을 소모하므로, 실무에서는 동적 해상도 타일링과 꼭 필요한 크롭 영역만 전달하는 전략으로 비용과 TTFT를 관리합니다.',
        related: ['rag/doc-parsing', 'rag/advanced-rag'],
      },
    },
  ],
};
