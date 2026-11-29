# DeMol-CIN fixed 500K capacity rehearsal

Run a single Kaggle1 T4x2 load-only observation on the fixed 500K train and 50K internal development views. Both processes retain the same previously submitted DeMol cellular graph loader and exact data bytes concurrently. The uniform 0.10 and zero DropPath modes share this loader. No model forward, optimizer update, checkpoint or metric selection is performed.

Record host and cgroup observations. Stop on an observed headroom below 3 GiB or after 30 minutes. The margin reserves space for the processes that start after loading, including model state, prefetch and retention. A completed load observation qualifies only the data-loading stage of the later frozen training pair.
