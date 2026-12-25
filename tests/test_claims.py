"""Jede Zahl aus README.md und App wird hier aus den echten Auswertungsfunktionen
neu berechnet. Toleranzband statt exakter Gleichheit von Anfang an (Lehre aus
rnn-demo/lstm-demo: eine einzelne Trainings-Trajektorie ist ueber viele Epochen
chaotisch empfindlich gegenueber Gleitkomma-Rundung zwischen Plattformen)."""
import pytest

import att_constants as C
import att_evaluation as ev
import att_model as m


@pytest.fixture(scope="module")
def sensitivity_rows():
    return ev.sensitivity_sweep()


@pytest.fixture(scope="module")
def t_sweep_rows():
    return ev.t_sweep()


def test_claim_sensitivity_rnn_vanishes_geometrically(sensitivity_rows):
    """RNN: praktisch null, aber (exakt per Complex-Step gemessen) keine Gleitkomma-Null."""
    by_T = {r["T"]: r for r in sensitivity_rows}
    assert 1e-22 < by_T[300]["rnn"] < 1e-20   # README: 5,84e-21
    assert 1e-42 < by_T[600]["rnn"] < 1e-40   # 4,87e-41
    assert 1e-84 < by_T[1200]["rnn"] < 1e-82  # 1,38e-83


def test_claim_sensitivity_attention_stays_usable_at_T_1200(sensitivity_rows):
    by_T = {r["T"]: r for r in sensitivity_rows}
    assert by_T[1200]["attention"] > 1e-4
    assert 1e-24 < by_T[1200]["lstm"] < 1e-22  # README: 1,03e-23 (LSTM >> RNN)
    assert by_T[1200]["rnn"] < by_T[1200]["lstm"]


def test_claim_sensitivity_ordering_holds_across_all_T(sensitivity_rows):
    """RNN faellt am schnellsten, Attention am langsamsten - ueber den ganzen
    gemessenen Bereich, nicht nur an den Endpunkten."""
    for row in sensitivity_rows:
        if row["T"] >= 10:  # bei T=2 liegt das LSTM unter dem RNN
            assert row["rnn"] <= row["lstm"] <= row["attention"] + 1e-12
        else:
            assert row["lstm"] < row["rnn"]


def test_claim_sensitivity_ordering_is_not_a_property_of_every_initialisation():
    """README: mit den Seeds 0 bis 7 ist RNN <= LSTM <= Attention bei T=40 in fünf, bei T=1200 in zwei von acht Fällen verletzt."""
    for T, verletzt in ((40, 5), (1200, 2)):
        n = 0
        for seed in range(8):
            rnn = m.sensitivity_to_signal(m.RNN(C.HIDDEN_DEFAULT, seed=seed), T)
            lstm = m.sensitivity_to_signal(m.LSTM(C.HIDDEN_DEFAULT, seed=seed), T)
            att = m.sensitivity_to_signal(m.Attention(C.HIDDEN_DEFAULT, seed=seed), T)
            n += not (rnn <= lstm <= att)
        assert n == verletzt, T


def test_claim_t_sweep_short_T_succeeds(t_sweep_rows):
    by_T = {r["T"]: r["rate"] for r in t_sweep_rows}
    assert by_T[10] >= 0.8  # Toleranz statt exaktem 100%


def test_claim_t_sweep_declines_with_T(t_sweep_rows):
    """Ehrlicher Befund: die Erfolgsquote sinkt trotz milder Verduennung mit
    T - kein perfektes T-unabhaengiges Training bei diesem einfachen Aufbau."""
    by_T = {r["T"]: r["rate"] for r in t_sweep_rows}
    assert by_T[150] <= by_T[10]
    assert by_T[150] < 0.5


def test_claim_gradient_check_below_1e_minus_6():
    assert ev.gradient_check() < 1e-6


def test_claim_reduction_check_degenerate_attention_is_exact():
    out = ev.reduction_check_degenerate_attention()
    assert out["identical"]
