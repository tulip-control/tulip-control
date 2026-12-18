"""Tests for transys.transys (part of transys subpackage)"""
import logging

import pytest

logging.basicConfig(level=logging.WARNING)
_logger = logging.getLogger(__name__)
logging.getLogger('tulip.transys.products').setLevel(logging.DEBUG)
from tulip import transys as trs
from tulip.transys.mathset import MathSet, PowerSet


def ts_test():
    ts = trs.FTS()
    ts.states.add('s0')
    assert('s0' in ts)
    assert('s0' in ts.nodes)
    assert('s0' in ts.states)
    states = {'s0', 's1', 's2', 's3'}
    ts.states.add_from(states)
    assert(set(ts.states) == states)
    ts.transitions.add('s0', 's1')
    ts.transitions.add_from([('s1', 's2'), ('s2', 's3'), ('s3', 's0')])
    ts.states.initial.add('s0')
    ts.states.initial.add_from({'s0', 's1'})
    ts.atomic_propositions.add('p')
    assert(set(ts.atomic_propositions) == {'p'})
    ts.states['s0']['ap'] = {'p'}
    ts.states['s1']['ap'] = set()
    ts.states['s2']['ap'] = set()
    ts.states['s3']['ap'] = set()
    assert(ts.states['s0']['ap'] == {'p'})
    for state in {'s1', 's2', 's3'}:
        assert(ts.states[state]['ap'] == set() )
    _logger.debug(ts)


def ba_test():
    ba = trs.BA()
    aps = ['p']
    ba.atomic_propositions |= {'p'}
    assert('p' in ba.atomic_propositions)
    assert(ba.atomic_propositions == MathSet(aps) )
    assert(ba.alphabet == PowerSet(aps) )
    ba.states.add_from({'q0', 'q1'})
    assert(set(ba.states) == {'q0', 'q1'})
    ba.states.initial.add('q0')
    assert(set(ba.states.initial) == {'q0'})
    ba.accepting.add('q1')
    assert(set(ba.accepting) == {'q1'})
    ba.transitions.add('q0', 'q1', letter={'p'})
    ba.transitions.add('q1', 'q1', letter={'p'})
    ba.transitions.add('q1', 'q0', letter=set() )
    ba.transitions.add('q0', 'q0', letter=set() )
    _logger.debug(ba)
    ba.save('ba.pdf')


def ba_ts_prod_test():
    ts = _make_ts()
    ba = _make_ba()
    ba_ts = trs.products.ba_ts_sync_prod(ba, ts)
    check_prodba(ba_ts)
    ts_ba, persistent = trs.products.ts_ba_sync_prod(ts, ba)
    states = {('s0', 'q1'), ('s1', 'q0'),
              ('s2', 'q0'), ('s3', 'q0')}
    assert(set(ts_ba.states) == states)
    assert(persistent == {('s0', 'q1')} )
    ba_ts.save('prod.pdf')


def check_prodba(ba_ts):
    states = {('s0', 'q1'), ('s1', 'q0'),
              ('s2', 'q0'), ('s3', 'q0')}
    assert(set(ba_ts.states) == states)
    assert(set(ba_ts.states.initial) == {('s0', 'q1'), ('s1', 'q0')})
    assert(

        ba_ts.transitions.find(
            [('s0', 'q1')], [('s1', 'q0')]
        )[0][2]['letter'] == set()
    )
    for si, sj in [('s1', 's2'), ('s2', 's3')]:
        assert(
            ba_ts.transitions.find(
                [(si, 'q0')], [(sj, 'q0')]
            )[0][2]['letter'] == set()
        )
    assert(
        ba_ts.transitions.find(
            [('s3', 'q0')], [('s0', 'q1')]
        )[0][2]['letter'] == {'p'}
    )

def on_the_fly_test():
    ba = _make_ba()
    ts = _make_ts()
    prodba = trs.OnTheFlyProductAutomaton(ba, ts)
    assert(set(prodba.states) == {('s0', 'q1'), ('s1', 'q0')})
    prodba.save('prodba_initialized.pdf')
    prodba.add_all_states()
    check_prodba(prodba)
    prodba.save('prodba_full.pdf')


@pytest.mark.parametrize(
    'successors',
    [
        ({1, 2}, {1}, {2}),
        ({1, 2}, {3}, {4}, {3}, {4}),
    ],
    ids=['branch-self-loops', 'branch-descendants'])
def test_on_the_fly_expands_all_branches(successors):
    """Keep every reachable state and transition in a branching graph."""
    product = _make_on_the_fly_graph_product(successors)
    product.add_all_states()
    expected_states = {(state, 'q') for state in range(len(successors))}
    expected_edges = {
        ((source, 'q'), (target, 'q'))
        for source, targets in enumerate(successors)
        for target in targets
    }
    actual_edges = {
        (source, target)
        for source, target, _ in product.transitions.find()
    }
    assert set(product.states) == expected_states
    assert actual_edges == expected_edges


def test_on_the_fly_returns_all_new_successors():
    """Return every new successor, and no states on a repeated call."""
    product = _make_on_the_fly_graph_product(({1, 2}, {1}, {2}))
    assert product.add_successors(0, 'q') == {(1, 'q'), (2, 'q')}
    assert product.add_successors(0, 'q') == set()


def test_on_the_fly_without_ts_successors():
    """Return no successors when the TS state has no outgoing edges."""
    product = _make_on_the_fly_graph_product((set(),))
    assert product.add_successors(0, 'q') == set()
    product.add_all_states()
    assert set(product.states) == {(0, 'q')}
    assert product.transitions.find() == []


def test_on_the_fly_without_enabled_ba_transitions():
    """Return no successors when the BA blocks the outgoing TS edge."""
    ts = trs.FTS()
    ts.states.add(0, ap=set())
    ts.states.initial.add(0)
    ts.transitions.add(0, 0)

    ba = trs.BA()
    ba.states.add_from(['q0', 'q1'])
    ba.states.initial.add('q0')
    ba.accepting.add('q1')
    ba.transitions.add('q0', 'q1', letter=set())

    product = trs.OnTheFlyProductAutomaton(ba, ts)
    assert product.add_successors(0, 'q1') == set()
    product.add_all_states()
    assert set(product.states) == {(0, 'q1')}
    assert product.transitions.find() == []


def _make_on_the_fly_graph_product(successors):
    """Create a product with a one-state BA that reads every TS label."""
    ts = trs.FTS()
    for state in range(len(successors)):
        ts.states.add(state, ap=set())
    ts.states.initial.add(0)
    for source, targets in enumerate(successors):
        for target in sorted(targets):
            ts.transitions.add(source, target)

    ba = trs.BA()
    ba.states.add('q')
    ba.states.initial.add('q')
    ba.accepting.add('q')
    ba.transitions.add('q', 'q', letter=set())
    return trs.OnTheFlyProductAutomaton(ba, ts)


def _make_ts():
    ts = trs.FTS()
    states = {'s0', 's1', 's2', 's3'}
    ts.states.add_from(states)
    ts.states.initial.add_from({'s0', 's1'})
    ts.atomic_propositions.add('p')
    ts.transitions.add_from(
        [('s0', 's1'), ('s1', 's2'),
         ('s2', 's3'), ('s3', 's0')])
    ts.atomic_propositions.add('p')
    ts.states['s0']['ap'] = {'p'}
    ts.states['s1']['ap'] = set()
    ts.states['s2']['ap'] = set()
    ts.states['s3']['ap'] = set()
    return ts


def _make_ba():
    ba = trs.BA()
    ba.atomic_propositions |= {'p'}
    ba.states.add_from({'q0', 'q1'})
    ba.states.initial.add('q0')
    ba.accepting.add('q1')
    ba.transitions.add('q0', 'q1', letter={'p'})
    ba.transitions.add('q1', 'q1', letter={'p'})
    ba.transitions.add('q1', 'q0', letter=set())
    ba.transitions.add('q0', 'q0', letter=set())
    return ba
