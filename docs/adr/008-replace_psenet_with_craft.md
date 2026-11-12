# 031. Replace PSENet with CRAFT

**Date**: 7/11/2026
**Status**: Drafted/Under review/**Accepted**

## Context
After labeling thousands of image, we realise that we cannot finetune PSENet with those images because of output mismatch. Therefore, we decided to change to another model. We are considering [TextBoxes](https://arxiv.org/abs/1611.06779), [YOLO](https://arxiv.org/abs/1506.02640), and [CRAFT](https://arxiv.org/abs/1904.01941)

## Decision
We decided to use CRAFT because of the test results. Test results are TBA

## Trade-off
CRAFT does not upload their training code due to copyright issue, so we will have to find an alternative way to finetune CRAFT for our data.