# Real-Time AR Word Search Solver

Classical computer vision only (Python, OpenCV, NumPy). No ML, no OCR, no pre-trained models.

## Run
    pip install -r requirements.txt
    python tools/make_synthetic.py --out data/synth --count 20      # writes data/words.txt too
    python -m ar_wordsearch --source 0 --words data/words.txt --debug

Keys: q quit, p pause, s snapshot, r reset.

## Work without waiting for teammates
Task	In plain words	Where	Owner
T1	Get video frames and clean them	video/	@Yazan-alkhadraa
T2	Find the grid and flatten it	grid/	@batolHasan
T3	Read letters and find words	reading/, search/	@HayyanSaleh
T4	Follow the paper quickly and steadily	tracking/	D
T5	Draw the lines on the paper	render/	E
T6 (optional)	Rebuild four OpenCV algorithms	experiments/T6/	A, B, C, E
B1 (bonus)	Arabic letters	reading/arabic.py	C
B2 (bonus)	Words that bend	search/freepath.py	E
## Rules
1. Edit only the files you own (see CODEOWNERS).
2. `contracts.py` and `fakes.py` are frozen. Changes need a PR approved by every affected owner.
3. Keep your class name and method signatures; `factory.py` depends on them.
4. Branch `tN/<topic>`, small PRs, one reviewer, tests green before merge. Merge at least every 2 days.
5. Log AI assistance in your own `docs/ai_log/TN.md`; they are concatenated into AI_LOG.md at the end.

## Status
T2 (grid detection) implemented. T1 has a baseline. T3, T4, T5 are baselines or stubs.
