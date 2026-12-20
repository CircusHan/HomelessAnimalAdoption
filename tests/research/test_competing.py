import unittest
import numpy as np
import pandas as pd
from research.competing import aalen_johansen, CensoringKM, horizon_target, observed, cause_specific_cif

class CompetingTests(unittest.TestCase):
    def test_tied_competing_events_conserve_mass(self):
        t=np.array([1,1,2,3]);e=np.array([1,2,0,1])
        r=aalen_johansen(t,e,[0,1,2,3],2)
        np.testing.assert_allclose(r,[[1,0,0],[.5,.25,.25],[.5,.25,.25],[0,.75,.25]])
        np.testing.assert_allclose(r.sum(1),1)

    def test_competing_exit_is_known_negative(self):
        t=np.array([1,2,3,4]);e=np.array([2,0,1,0])
        y,w=horizon_target(t,e,3,CensoringKM().fit(t,e))
        np.testing.assert_array_equal(y,[0,0,1,0])
        self.assertGreater(w[0],0);self.assertEqual(w[1],0)

    def test_complete_followup_reduces_to_binary_target(self):
        t=np.array([1.,2.,9.,10.]);e=np.array([1,2,1,0])
        y,w=horizon_target(t,e,5,CensoringKM().fit(t,e))
        np.testing.assert_array_equal(y,[1,0,0,0]);np.testing.assert_allclose(w,1)

    def test_censoring_at_horizon_is_known_under_event_before_censor_ties(self):
        t=np.array([1.,2.,2.,3.]);e=np.array([1,0,2,0])
        g=CensoringKM().fit(t,e)
        self.assertEqual(g.at(2),.5)
        y,w=horizon_target(t,e,2,g)
        np.testing.assert_array_equal(y,[1,0,0,0])
        np.testing.assert_allclose(w,1)

    def test_future_outcomes_are_masked(self):
        d=pd.DataFrame(dict(intake_time=pd.to_datetime(['2024-01-01']*2),end_time=pd.to_datetime(['2024-01-03','2024-01-10']),outcome_type=['입양','안락사'],duration_days=[2.,9.]))
        t,e=observed(d,'2024-01-05');np.testing.assert_array_equal(e,[1,0]);np.testing.assert_array_equal(t,[2,4])
        d.loc[0,'outcome_type']='unknown'
        with self.assertRaises(ValueError):observed(d,'2024-01-05')

    def test_cause_specific_integration_analytic_constant_hazards(self):
        class M:
            def __init__(self,rate):self.times=np.arange(1,11.);self.H0=self.times*rate
            def risk(self,X):return np.zeros(len(X))
        r=cause_specific_cif([M(.1),M(.2)],np.zeros((3,1)),[1,5,10])
        np.testing.assert_allclose(r[:,:,0],np.tile(np.exp(-.3*np.array([1,5,10])),(3,1)))
        np.testing.assert_allclose(r[:,:,1],(1-r[:,:,0])/3)
        np.testing.assert_allclose(r.sum(2),1)

if __name__=='__main__':unittest.main()
