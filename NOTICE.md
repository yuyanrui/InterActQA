# Code provenance

The InterActR1 training implementation is adapted from [VideoRFT](https://github.com/QiWang98/VideoRFT), commit `bba609969e66c66e152b15399488f0ad94051e3a`, which builds on Hugging Face Open-R1 and R1-V.

The original copyright notices are retained in the adapted trainer. The applicable Apache License 2.0 is included in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt). The changes include image-only inputs, entity grounding and interaction rewards, masked SFT, explicit old-policy probability tracking, and separate inference and scoring entry points.

The Apache License 2.0 applies to the software code in this repository. Source images remain subject to the licenses of their respective datasets (HICO-DET, V-COCO, and NVI); usage terms for InterActQA annotations will accompany the dataset release.
