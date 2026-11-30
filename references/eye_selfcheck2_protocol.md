# E44: the self-check with every piece of evidence counted once (registered protocol)

Registered 30 November 2026, before any code for this test was written, while E43 was still running.

## Observed failure, and its cause

E43's check keeps a pooled reading only if J = Σ over cells of the shape fit + the log-probability of the reading as text goes up. On its first three fresh faces it rejected two readings that pooling had in fact improved (95.7% of tokens kept where the pooled reading had 98.4%; 93.8% where it had 95.3%).

J counts the same evidence many times. In a typeface every occurrence of a character is the same image; a form seen 500 times is one observation of its shape, not 500. And the text's log-probability charges a sign its base rate at every occurrence, which E42 showed must enter once per form. The pooling rule of E42 maximises, for each form, shape + log P(sign) + Σ over its occurrences of [log p(sign | context) − log P(sign)]. A check has to add up the same quantity.

## One change

The check uses

  J₂(R) = Σ over forms f on the page of { shape(f, R's sign for f) + log P(sign) + Σ over f's occurrences of [ log p(sign | context in R) − log P(sign) ] },

which is E42's objective evaluated on the reading itself. A round of pooling is kept only if J₂ rises; otherwise the reader stops with the reading it had. No parameter is added and nothing is chosen on any face.

## Test

The eleven fresh faces of E43 and the 47 faces of E40 and E42, on the pages of E43. E43's check has been scored on the fresh faces before this one, so neither group is blind; the rule above was fixed by derivation, not by those scores. For each face: tokens read and bits above the canonical text at the first reading, after E42's pooling without a check, with E43's check, and with this one.

## Predictions, fixed now

1. No face is read worse than its first reading by more than one point of tokens.
2. On the faces where E42's pooling gained more than one point, this check keeps at least three quarters of that gain on average.
3. The three faces that collapsed in E42 are read within one point of their first reading.

## Decision

* **The reader gets used to a typeface safely** if all three hold.

## Resources

CPU only, 2 threads, 5 GB. No training. Saved face by face.
