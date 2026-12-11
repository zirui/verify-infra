; TP2, EP1. Dense router is replicated; the two FC1 rows are distinct shards.
; Model the L2 numerator only: the optimizer keeps a local parameter on
; tp_rank == 0 or tensor_model_parallel. Contributions are squared norms.
(set-logic QF_LRA)
(declare-const dense Real)
(declare-const shard0 Real)
(declare-const shard1 Real)
(assert (and (>= dense 0) (>= shard0 0) (>= shard1 0)))
(define-fun logical () Real (+ dense shard0 shard1))
(define-fun counted ((dense-tag Bool) (expert-tag Bool)) Real
  (+ dense shard0 (ite dense-tag dense 0) (ite expert-tag shard1 0)))
(push)
(assert (not (= (counted false true) logical)))
(check-sat) ; unsat for every norm in the stated ownership geometry
(pop)
(push)
(assert (> shard1 0))
(assert (= (counted false false) logical))
(check-sat) ; unsat: an unmarked, nonzero remote shard must undercount
(pop)
(assert (= dense 9)) (assert (= shard0 16)) (assert (= shard1 144))
(check-sat)
(get-value (logical (counted false false))) ; GPU witness: 169 versus 25
