# Translation and extraction notes

- Source detected as selectable-text PDF with a two-column layout.
- Text was extracted directly; no OCR was used.
- Page renders were inspected for Algorithms 1-2, Figures 1-7, and Tables I-III.
- Figure/table crops are tight crops from 120 dpi page renders. Captions remain transcribed in the reader rather than embedded in every crop.
- `step size` is translated as “步长”, but PDF pp.8-9 explicitly define it as the A* search range in that experiment; it should not be silently equated with the RRT* steering distance.
- Table II values are improvement percentages of NRRT* versus RRT*/IRRT*, not raw time or raw node counts.
- The paper shows error bars and discusses standard deviation, but the experimental repetition count used for those statistics is not clearly stated in the relevant text; do not infer it from the 12 training start-goal pairs.
- This is a focused bilingual reader for the user's requested method and comparison questions. References and author biographies are indexed but not translated block-by-block.
- No source pages were OCR-uncertain. Mathematical typography in equations was checked visually but equations were summarized rather than re-typeset in full.
