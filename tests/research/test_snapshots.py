import unittest
from research.snapshots import normalize,transitions

def snap(day,rows):
    return dict(metadata=dict(observed_start=f'2026-12-{day:02d}T00:00:00+00:00',observed_end=f'2026-12-{day:02d}T00:01:00+00:00',complete=True),records=rows)
def row(state):return dict(desertionNo='a',processState=state,updTm='2026-12-20',careTel='private')
class SnapshotTests(unittest.TestCase):
    def test_no_inference_from_absence_and_gap_bounds(self):
        events=transitions([snap(17,[row('보호중')]),snap(18,[]),snap(20,[row('종료(입양)')])])
        self.assertEqual(len(events),1);self.assertIn('12-17',events[0]['observed_lower']);self.assertIn('12-20',events[0]['observed_upper'])
        self.assertFalse(events[0]['physical_event_date_verified'])
    def test_terminal_first_seen_is_not_exact_event(self):
        self.assertIsNone(transitions([snap(20,[row('종료(입양)')])])[0]['observed_lower'])
    def test_revision_is_flagged(self):
        e=transitions([snap(17,[row('종료(입양)')]),snap(20,[row('보호중')])])
        self.assertEqual(e[-1]['kind'],'revision_or_reopening')
    def test_validation_and_privacy(self):
        self.assertNotIn('careTel',normalize([row('보호중')])[0])
        with self.assertRaises(ValueError):normalize([row('보호중')]*2)
        with self.assertRaises(ValueError):normalize([row('unknown')])
if __name__=='__main__':unittest.main()
