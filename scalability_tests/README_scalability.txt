DEUCALION MOLECULAR DYNAMICS — SCALABILITY OUTPUTS

Input: scalability_results.csv (81 measurements, 3 versions x 9 thread counts x 3 repetitions)

Figures (PNG previews and vector PDF for LaTeX):
  execution_time.pdf / .png   Mean time vs OpenMP threads (logarithmic time axis)
  speedup.pdf / .png          Speedup vs OpenMP threads, with ideal speedup
  efficiency.pdf / .png       Parallel efficiency, with ideal efficiency

Derived table:
  scalability_summary.csv    Time mean, sample stdev, min/max (ms), speedup, efficiency

Report text:
  scalability_results_section.tex   LaTeX section to replace existing placeholder.

Reproducibility:
  plot_scalability.py        Python script to recalculate figures and summary.

To run on your own Windows machine:
1. Place plot_scalability.py in cp-tp-git/scalability_tests/
2. Keep the source CSV at scalability_tests/results/scalability_results.csv
3. Run from PowerShell:
     cd "C:\Users\bruna\Desktop\MEI\Computação Paralela\cp-tp-git\scalability_tests"
     python plot_scalability.py
   (Requires pandas and matplotlib.)
4. Figures appear in scalability_tests/figures/.
5. Copy speedup.pdf alongside the main IEEE .tex file, then insert the LaTeX snippet
   in Results and Discussion, replacing the existing placeholder scaling table.

Interpretation:
- All three implementations were timed in the SAME 81-measurement campaign.
- Each T(1) is the 3-run mean for that implementation.
- The V1.1 48-thread series (3254, 3119, 3596 ms) has noticeably higher variation.
- A few measurements yield >100% efficiency due to measurement fluctuations.
- One A64FX node has 48 compute cores; no test above 48 physical cores here.
- The earlier validation checked output agreement at 48 threads, not formally race freedom.
- For job 2238828: 82 CSV lines, completed and exit 0; check its .err file too.
