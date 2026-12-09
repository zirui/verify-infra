; Exact unpadded 2-source x 2-owner exchange: lengths are arbitrary, including zero.
(set-logic QF_LIA)
(declare-const a Int) ; source 0 -> owner 0
(declare-const b Int) ; source 0 -> owner 1
(declare-const c Int) ; source 1 -> owner 0
(declare-const d Int) ; source 1 -> owner 1
(declare-const t Int) ; one labelled route copy, not one unique input token
(define-fun swap-middle ((x Int) (left Int) (right Int)) Int
  (ite (< x a) x (ite (< x (+ a left)) (+ x right)
                 (ite (< x (+ a left right)) (- x left) x))))
(define-fun size () Int (+ a b c d))
(assert (and (>= a 0) (>= b 0) (>= c 0) (>= d 0) (>= t 0) (< t size)))
(check-sat)
(define-fun sent () Int (swap-middle t b c)) ; [a,b,c,d] -> [a,c,b,d]
(define-fun back () Int (swap-middle t c b))
(assert (or (< sent 0) (>= sent size) (< back 0) (>= back size)
            (distinct (swap-middle sent c b) t) (distinct (swap-middle back b c) t)))
(check-sat) ; unsat: bounded indices, mutual inverses, hence no lost or duplicated copy
