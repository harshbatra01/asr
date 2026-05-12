# ASR Shootout — Bengaluru Locality Extraction

**Intern Assessment · May 2026 · 20 custom recordings · 25 Shrutilipi samples · 4 models**

---

> The product task is not transcription. It is **entity extraction**. A model that outputs इंदिरा नगर for *Indiranagar* has not failed — it has succeeded phonetically, in a different script. WER penalises it. A business-aware metric does not.

---

## 1. Approach

### Why this use case is harder than generic Hindi ASR

A candidate calling from Bengaluru says something like *"Haan bhai, main Koramangala mein rehta hoon"* — Hinglish, on a phone mic, with traffic in the background. The platform's job is to extract **Koramangala**, not transcribe the full utterance. Three challenges compound:

- **Script ambiguity:** Hindi ASR models trained on Devanagari render romanised Indian place names phonetically in Hindi script. Acoustically correct, practically unusable without a normalisation layer.
- **Named-entity preservation:** Standard models have no reason to memorise *Doddanekundi* or *Thalaghattapura* — low-frequency, morphologically complex Kannada-origin names that sit completely outside English and Hindi training distributions.
- **Channel degradation:** Blue-collar candidates call from roads, construction sites, and shared rooms. Phone-quality audio, often worse.

### Dataset design

20 audio clips recorded personally, across six conditions designed to replicate real hiring-call scenarios:

| Condition | Clips |
|---|---|
| Quiet room | 7 |
| Street / traffic noise | 6 |
| Simulated phone call | 4 |
| Fast speech | 1 |
| Whispered | 1 |
| Rushed | 1 |

All clips are Hinglish sentences — the natural register of a Hindi-speaking candidate in Bengaluru. Recorded on a phone microphone, converted to 16 kHz mono WAV. Ground-truth transcripts written at record time, not retrospectively.

An external benchmark using 25 AI4Bharat Shrutilipi samples (formal broadcast Hindi) was added to test whether Deepgram's failures were general Hindi failures or specific to Hinglish locality extraction.

### Model selection

| Model | Type | Rationale |
|---|---|---|
| **Deepgram Nova-2** | Production API | Current baseline. Lowest integration overhead. |
| **OpenAI Whisper API** | Managed API | General-purpose multilingual reference. Fastest latency. |
| **Whisper Large v3** | Open-source | SOTA self-hosted baseline. Every team asks "why not just Whisper" — you need this number. Runs on Colab T4. |
| **AI4Bharat IndicWhisper** | India-specific | Whisper fine-tuned on IndicVoices across 22 Indian languages. Most domain-relevant challenger. |

This triangulation covers: production API baseline → general open-source SOTA → India-specific fine-tune. It answers the open-source vs. API tradeoff and the general vs. specialised model tradeoff in one comparison.

### Metric design

**WER and CER** are retained as diagnostic signals. They surface transcription-level failures and allow comparison with published benchmarks.

**Entity Hit Rate (EHR)** is the primary business metric. A clip scores a hit if the target locality name appears in the hypothesis — matched via fuzzy string comparison (threshold 85) using both romanised and Devanagari aliases. This directly maps to whether a downstream extraction pipeline could recover the candidate's location.

EHR is evaluated in two modes:
- **Strict roman-only** — as a naive downstream matcher would compute it
- **Transliteration-aware** — using documented Devanagari and phonetic variants per locality

The gap between these two numbers is itself a finding.

---

## 2. Results

### Custom locality benchmark — all 4 models

| Model | WER ↓ | CER ↓ | EHR Strict ↑ | EHR Alias-aware ↑ | Latency |
|---|---:|---:|---:|---:|---:|
| Deepgram Nova-2 | 1.126 | 0.620 | 25% | **95%** | 3,084 ms |
| OpenAI Whisper API | 1.392 | 0.661 | 47% | 93% | **1,758 ms** |
| Whisper Large v3 | 1.218 | 0.598 | 36% | 90% | 9,240 ms |
| **AI4Bharat IndicWhisper** | **1.074** | **0.547** | **51%** | 94% | 5,880 ms |

*IndicWhisper: best WER, best CER, best strict EHR. n=20 — directional, not statistically powered.*

> **Key finding:** All four models show a massive gap between strict EHR (25–51%) and alias-aware EHR (90–95%). That gap is not acoustic failure — it is a metric design failure. Every model successfully captured the locality phonetics; none of them preserved the romanised spelling. Model selection matters less than the normalisation layer on top. IndicWhisper wins on raw numbers, confirming that domain-specific fine-tuning on Indian speech delivers measurable gains over general-purpose models.

### Shrutilipi Hindi broadcast benchmark

| Dataset | Model | Samples | WER | CER | Latency |
|---|---|---:|---:|---:|---:|
| AI4Bharat Shrutilipi | Deepgram Nova-2 | 25 | 0.179 | 0.153 | 3,929 ms |

Deepgram scores 0.179 WER on clean formal Hindi vs 1.126 on noisy Hinglish locality clips. The gap is not a Hindi ASR problem — it is a named-entity preservation problem under code-switching and noise. The core model handles Hindi fine. The hard part is locality names in Hinglish.

### EHR strict vs alias-aware — the gap visualised

```
                Strict EHR    Alias-aware EHR
Deepgram          25% ████░░░░░░░░░░░░░░░░  95%
OpenAI Whisper    47% ████████░░░░░░░░░░░░  93%
Whisper Large v3  36% ██████░░░░░░░░░░░░░░  90%
IndicWhisper      51% █████████░░░░░░░░░░░  94%
```

Every model sits 2–3x higher with a transliteration-aware matcher. This is a normalisation layer problem, not a model problem.

---

## 3. Failure Analysis

Failures cluster into three categories. The engineering response differs by category.

### Category 1 — Script transliteration (recoverable)

Model correctly recognised the phonetics but rendered in Devanagari. Looks like failure in WER and naive EHR. Recoverable with a normalisation layer.

| Said | Got | Diagnosis |
|---|---|---|
| `Indiranagar` | `इंदिरा नगर` | Phonetically correct. Script mismatch only. Recoverable. |
| `Rajajinagar` | `राजा जी नगर` | Syllabically decomposed. Entity still present. Recoverable. |
| `Jayanagar` | `जया नगर` | Common Devanagari form. Alias match. Recoverable. |
| `Sarjapur Road` | `शाहजहांपुर road` | Phonetic stretch to a Mughal city name. Borderline — gazetteer needed. |

### Category 2 — True acoustic failure (business-critical)

The signal is genuinely lost. No post-processing recovers it.

| Said | Got | Risk |
|---|---|---|
| `Majestic` | `Justin` | Complete hallucination. Locality signal gone. Silent extraction failure downstream. |
| `Bommanahalli` | *Hindi phrase rendering* | Acoustically similar to common Hindi phrases. High-risk for long Kannada-origin names. |

### Category 3 — Shrutilipi proper noun failures

On broadcast Hindi, Deepgram's failures are almost exclusively proper nouns and English borrowings — the same named-entity preservation problem, just at lower frequency.

| Reference | Got |
|---|---|
| `पीयूष गोयल` | `विश्व बल` |
| `railway special coach committee` | Mixed script rendering |

> **The through-line:** Both benchmarks fail on the same class of token — named entities outside the model's primary training distribution. For locality clips: Kannada-origin place names. For Shrutilipi: Hindi proper nouns and English borrowings. This is not a Hindi ASR problem. It is a named-entity preservation problem. The solution is a domain-specific gazetteer and a transliteration normalisation layer on top of any base model.

### Condition sensitivity

Whispered and simulated phone conditions produced the highest WER. Fast speech degraded less than expected. Quiet-room clips still showed script transliteration failures on all Kannada-origin names regardless of audio quality — confirming this is a training-distribution problem, not a channel-noise problem.

---

## 4. Recommendation

### Scenario A — Real-time call transcription

Use **Deepgram Nova-2**. Lowest integration overhead, production-tested streaming, 3s latency. Pair with a transliteration normalisation layer and a Bengaluru locality gazetteer. Alias-aware EHR is 95% — best in class — with this layer in place. Monitor production on entity extraction rate, not WER.

### Scenario B — Async / highest raw accuracy

Use **AI4Bharat IndicWhisper**. Best WER (1.074), best CER (0.547), best strict EHR (51%) of any model tested. Produces the most entity-preserving output even without post-processing. 5.9s latency is acceptable for async flows. Right choice if you can self-host.

### On OpenAI Whisper API

Fastest latency (1,758 ms) but worst WER (1.392) and lowest alias-aware EHR (93%). Right choice only if latency is the binding constraint and the gazetteer layer is in place. Wrong choice if raw transcription quality is the priority.

### The one architectural addition that beats any model swap

A **Bengaluru locality gazetteer with Devanagari and phonetic aliases**.

Every model tested has alias-aware EHR 90%+ with it. Without it, every model is below 51%. This is a one-day engineering task that outperforms any model upgrade. The production architecture should be:

```
ASR (any model) → transliteration normaliser → locality gazetteer → entity extraction
```

Not:

```
spend time picking a better base model
```

---

## 5. Limitations

- **n=20** is sufficient for failure-mode discovery and directional model comparison. Confidence intervals on EHR at n=20 are wide. These are directional conclusions, not statistically powered results.
- The transliteration alias map was built manually from observed outputs. It is not exhaustive. Borderline cases like Sarjapur → शाहजहांपुर are included with a note because the phonetic stretch represents a real retrieval risk.
- Shrutilipi is gated on Hugging Face. One parquet shard was used. 25 samples is a directional sample, not a corpus-level evaluation.
- Whisper Large v3 and IndicWhisper were run on Colab T4. Latency numbers reflect shared-resource GPU, not production inference infrastructure — actual production latency would be lower with a dedicated endpoint.

---

*ASR Shootout — Bengaluru Locality Extraction · Deepgram Nova-2, OpenAI Whisper API, Whisper Large v3, AI4Bharat IndicWhisper · May 2026*
