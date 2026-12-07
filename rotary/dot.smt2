(set-logic QF_NRA)
(declare-const c Real)
(declare-const s Real)
(declare-const qx Real)
(declare-const qy Real)
(declare-const kx Real)
(declare-const ky Real)
(define-fun dot ((x Real) (y Real) (u Real) (v Real)) Real (+ (* x u) (* y v)))
(define-fun rx ((x Real) (y Real)) Real (- (* c x) (* s y)))
(define-fun ry ((x Real) (y Real)) Real (+ (* s x) (* c y)))
(define-fun original () Real (dot qx qy kx ky))
(assert (= (+ (* c c) (* s s)) 1))
(check-sat) ; the unit-circle premise is satisfiable
(push)
(assert (distinct (dot (rx qx qy) (ry qx qy) (rx kx ky) (ry kx ky)) original))
(check-sat) ; unsat: a common rotation preserves the dot for every pair
(pop)
; Dropping the imaginary component turns the complex multiply into scaling by c.
(assert (distinct (= (dot (* c qx) (* c qy) (* c kx) (* c ky)) original)
                  (or (= s 0) (= original 0))))
(check-sat) ; unsat: the cast passes exactly at those two blind spots
