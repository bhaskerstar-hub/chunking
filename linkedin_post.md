# LinkedIn Post

---

I spent the last month breaking a 355-page book into pieces four different ways and asking an AI 10 questions each time. Here's what surprised me.

The four approaches I tested:
→ Cut every 512 characters (simple and fast)
→ Cut at natural paragraph and sentence breaks (slightly smarter)
→ Cut where the topic actually changes (uses AI to find the shifts)
→ Old-school keyword search — no AI at all

Results, scored 0 to 10:

Simple cuts: 7.1
Natural breaks: 7.35
Topic-aware cuts: 8.2 ← winner
Keyword search: 7.25

The topic-aware approach won. But two things surprised me.

First: the difference is only 1 point on paper — but in practice it's the difference between answers that are "roughly right" and answers that are "actually complete." When a question requires understanding context from surrounding paragraphs, the topic-aware approach delivered. The others didn't.

Second: keyword search nearly matched the "smart" approaches. For questions with precise technical terms like acronyms, framework names, or specific method names, searching by keyword found the right passage every single time. No embeddings needed.

The biggest lesson wasn't about which method wins. It was what happens when the answer is spread across the whole document, not sitting in one place. All four approaches struggled equally. The question required connecting ideas from two different chapters — and no amount of clever slicing fixes that.

Some knowledge can't be retrieved by finding the right chunk. It has to be retrieved by understanding relationships between ideas across the whole text.

Most teams spend weeks writing better prompts. They should spend more time on how they break up their documents first.

Full writeup and open-source code in the comments.

---

#AIEngineering #RAG #NLP #LLM #BuildingAI
