"""Scripted controls for isolated browser fixtures. No model required."""

import os

import pytest

from evals.browser.sites import advanced, mount
from jarvis.tools.builtin.browser import (
    SignInRequired,
    browser_session,
    chromium,
    controls,
    isolated_page,
)


def test_synthetic_sites_are_solvable_and_credentials_stay_out_of_snapshots():
    with chromium(executable_path=os.getenv("EVAL_CHROMIUM")) as browser:
        for task in advanced():
            with isolated_page(browser) as page:
                check = mount(page, task)
                with browser_session(page, approve=lambda *_: True) as session:
                    assert not check(task["answer"])
                    for name, value in task["steps"]:
                        screen = session.snapshot()
                        control = next(
                            item for item in controls(screen, []).values() if item.name == name
                        )
                        session.act(screen, control, value, None)
                    if task["id"] == "signin":
                        with pytest.raises(SignInRequired):
                            session.snapshot()
                    else:
                        assert task["answer"] in session.snapshot()
                    assert check(task["answer"])
                    assert not check("unrelated")


def test_product_search_supports_specific_and_empty_result_queries():
    from evals.browser.sites import search_results

    assert "Next page" in search_results("desk lamp")
    assert "Next page" in search_results("Lamp")
    assert "Next page" not in search_results("keyboard")


def test_chromium_lifetime_confines_storage_and_network():
    with chromium(executable_path=os.getenv("EVAL_CHROMIUM")) as browser:
        with isolated_page(browser) as page:
            mount(page, advanced()[0])
            page.evaluate("localStorage.setItem('trial','one')")
            assert page.evaluate("fetch('/unapproved').then(()=>false).catch(()=>true)")
        assert page.is_closed()
        with isolated_page(browser) as other:
            mount(other, advanced()[0])
            assert other.evaluate("localStorage.getItem('trial')") is None
    assert not browser.is_connected()
