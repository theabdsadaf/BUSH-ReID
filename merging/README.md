# Duke V2 checkpoint merging

The V2 optimization learns softmax coefficients over five source checkpoints. It combines floating-point state tensors using the coefficients and requires matching non-floating buffers. The original program tracks clean validation mAP, masked validation mAP, their combined score and the lowest observed training loss. The saved checkpoints retain the coefficients and source epochs.

The step-200 merge scored 93.59 Rank-1 and 93.28 mAP at four frames, and 93.87 Rank-1 and 93.77 mAP at eight frames. Standalone E145 achieved higher eight-frame Rank-1 and E150 achieved higher eight-frame mAP. [Official test results](../results/official.csv)

## MARS step 23

The [rebuild command](mars_step23.py) checks all four source MD5 values and epochs, preserves non-floating buffers, and merges model and head tensors with the recorded coefficients. Supply the original E70, E100, E105 and E150 files in that order.

~~~bash
python merging/mars_step23.py E70.pt E100.pt E105.pt E150.pt --output step23.pt
~~~
