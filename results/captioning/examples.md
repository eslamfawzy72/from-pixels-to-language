# Captions side by side

The same test photos captioned by every model (photo numbers are positions in the CUB test split).
One human caption is shown per photo; every model is scored against all of them (about 10).

## Photo #5516

**Human:** this bird has a red head black white and brown wings and a pointy beak

| Model | Decoding | Caption | CIDEr (this photo) |
|---|---|---|---|
| Plain LSTM (Show and Tell) | greedy | this bird has a white belly and breast with a black crown and long pointy bill | 0.30 |
| Plain LSTM (Show and Tell) | beam 3 | this bird has wings that are brown and has a white belly | 0.29 |
| LSTM + attention (Show, Attend and Tell) | greedy | this bird has a red head and a white belly | 2.95 |
| LSTM + attention (Show, Attend and Tell), final | beam 3 | this bird has wings that are black and has a red head | 3.62 |
| BLIP base, zero-shot (benchmark) | beam 3 | a bird on a tree | 0.01 |
| BLIP base, zero-shot, prompt "this bird has" (benchmark) | beam 3 | this bird has a red head | 1.78 |

## Photo #334

**Human:** this bird has ruffled feathers on the top of its head it is all blue with its head being a darker blue and the wings and tail have some black and brown mixed in

| Model | Decoding | Caption | CIDEr (this photo) |
|---|---|---|---|
| Plain LSTM (Show and Tell) | greedy | this bird has a white belly and breast with a black crown and long pointy bill | 0.03 |
| Plain LSTM (Show and Tell) | beam 3 | this bird has wings that are brown and has a white belly | 0.02 |
| LSTM + attention (Show, Attend and Tell) | greedy | this bird is blue with black and has a very short beak | 2.78 |
| LSTM + attention (Show, Attend and Tell), final | beam 3 | this bird is blue with black and has a very short beak | 2.78 |
| BLIP base, zero-shot (benchmark) | beam 3 | a blue bird perched on a branch of a tree | 0.26 |
| BLIP base, zero-shot, prompt "this bird has" (benchmark) | beam 3 | this bird has blue feathers | 0.47 |

## Photo #2054

**Human:** the bird has a black bill that is long and sharp

| Model | Decoding | Caption | CIDEr (this photo) |
|---|---|---|---|
| Plain LSTM (Show and Tell) | greedy | this bird has a white belly and breast with a black crown and long pointy bill | 0.14 |
| Plain LSTM (Show and Tell) | beam 3 | this bird has wings that are brown and has a white belly | 0.53 |
| LSTM + attention (Show, Attend and Tell) | greedy | this bird has a blue crown a white belly and a blue back | 0.86 |
| LSTM + attention (Show, Attend and Tell), final | beam 3 | this bird has wings that are blue and has a white belly | 4.57 |
| BLIP base, zero-shot (benchmark) | beam 3 | a blue bird is flying over a bird feeder | 0.35 |
| BLIP base, zero-shot, prompt "this bird has" (benchmark) | beam 3 | this bird has blue and white feathers | 1.28 |

## Photo #1491

**Human:** this colorful small bird gas a blue body a grey and black beak with brown wing bars

| Model | Decoding | Caption | CIDEr (this photo) |
|---|---|---|---|
| Plain LSTM (Show and Tell) | greedy | this bird has a white belly and breast with a black crown and long pointy bill | 0.00 |
| Plain LSTM (Show and Tell) | beam 3 | this bird has wings that are brown and has a white belly | 0.31 |
| LSTM + attention (Show, Attend and Tell) | greedy | this bird is blue with brown and has a very short beak | 2.71 |
| LSTM + attention (Show, Attend and Tell), final | beam 3 | this bird is blue with brown and has a very short beak | 2.71 |
| BLIP base, zero-shot (benchmark) | beam 3 | a small blue bird perched on a wooden post | 0.25 |
| BLIP base, zero-shot, prompt "this bird has" (benchmark) | beam 3 | this bird has blue and brown feathers | 0.68 |

## Photo #2150

**Human:** the small bird has a short pointed light pink beak the majority of the body is dark grey except for lower belly and abdomen being light grey

| Model | Decoding | Caption | CIDEr (this photo) |
|---|---|---|---|
| Plain LSTM (Show and Tell) | greedy | this bird has a white belly and breast with a black crown and long pointy bill | 0.43 |
| Plain LSTM (Show and Tell) | beam 3 | this bird has wings that are brown and has a white belly | 1.68 |
| LSTM + attention (Show, Attend and Tell) | greedy | this bird has wings that are black and has a white belly | 3.75 |
| LSTM + attention (Show, Attend and Tell), final | beam 3 | this bird has wings that are black and has a white belly | 3.75 |
| BLIP base, zero-shot (benchmark) | beam 3 | a small bird sitting on the ground | 0.00 |
| BLIP base, zero-shot, prompt "this bird has" (benchmark) | beam 3 | this bird has black feathers | 0.01 |
