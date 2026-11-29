import IlmTheory

/-! Run `lake env lean Audit.lean`. Every listed theorem must depend only on
`propext`, `Classical.choice` and `Quot.sound` (no `sorryAx`, no custom axiom). -/

open IlmTheory

#print axioms gibbs
#print axioms gibbs_strict
#print axioms crossEntropy_eq
#print axioms neg_log_max_le_entropy
#print axioms set_logloss_le
#print axioms excessRisk_eq_kl
#print axioms excessRisk_nonneg
#print axioms sufficient_no_excess
#print axioms zero_excess_sufficient
#print axioms injective_no_excess
#print axioms tilt_support
#print axioms gain_le_kl
#print axioms tilt_attains
#print axioms presence_tilt_loss
#print axioms presence_partition
#print axioms presence_gain
#print axioms presence_gain_le
#print axioms presence_optimal
#print axioms mixture_le_max
#print axioms tilt_can_sharpen
#print axioms compensation
#print axioms blind_gain_le
#print axioms aware_gain_le
#print axioms optimal_gap
#print axioms exchange_gap
#print axioms mixture_novel_bound
#print axioms rearrangement_lossless
#print axioms plate_perm_invariant
#print axioms order_task_impossible
#print axioms order_code_lower
#print axioms distinct_order_code
#print axioms binary_superposition_not_injective
#print axioms separated_decodes
#print axioms close_confusable
#print axioms Descriptor.short_words_resolved
#print axioms Descriptor.long_words_merge
#print axioms Descriptor.bin_transposition_invariant
#print axioms invariant_state_fails
#print axioms two_answer_logloss
#print axioms two_part_state
#print axioms exact_self_fed_iff
#print axioms separator_breaks_identity
#print axioms killed_chain_mass
#print axioms reliability_bound
#print axioms blind_no_both_correct
#print axioms both_correct_le_flips
#print axioms memorization_capacity
#print axioms unmemorizable_labeling
#print axioms nextAfter_map
#print axioms induction_equivariant
#print axioms induction_rebinds
#print axioms table_cannot_follow_rename
#print axioms tilt_loss_deriv
#print axioms tilt_descent
#print axioms tilt_descent_rest
#print axioms replicator
#print axioms gate_deriv
#print axioms gate_curvature
#print axioms gate_slope_zero
#print axioms softmax_grad
#print axioms logit_step
#print axioms table_local
#print axioms table_kernel_diag
#print axioms identical_glyphs_same_update
#print axioms single_example_transfer
#print axioms ce_gap_eq_kl_gap
#print axioms kn_normalised
#print axioms cutoff_normalised
#print axioms cutoff_tv
