"""Retrieved evidence must include available continuations without mixing sources."""

from dataclasses import replace

import pytest

from rag_learning.context import build_context_windows
from rag_learning.models import Chunk


def chunk(index, text, page=121, document='book'):
    return Chunk(f'{document}:{index}', document, f'{document}.pdf', text, page)


def test_completes_a_retrieved_mid_sentence_with_same_page_context():
    chunks = [
        chunk(0, 'Supervised learning studies labeled examples.'),
        chunk(1, 'New hidden units need a significant'),
        chunk(2, 'performance improvement before publication.'),
    ]
    anchor = replace(chunks[1], rank_score=0.5)
    windows = build_context_windows([anchor], chunks)
    assert len(windows) == 1
    assert windows[0].anchor is anchor
    assert 'Supervised learning' in windows[0].text
    assert 'significant' in windows[0].text
    assert 'performance improvement before publication.' in windows[0].text
    assert windows[0].chunk_ids == ('book:0', 'book:1', 'book:2')
    assert windows[0].page_numbers == (121,)


def test_adds_adjacent_page_continuations_and_reports_the_actual_page_range():
    chunks = [chunk(0, 'The prior assumes', 362),
              chunk(1, 'translation invariance. Preserving spatial detail requires', 363),
              chunk(2, 'a different architecture.', 364)]
    window = build_context_windows([chunks[1]], chunks)[0]
    assert all(c.text in window.text for c in chunks)
    assert window.page_number == 362
    assert window.page_end == 364
    assert window.page_numbers == (362, 363, 364)
    assert '第 362 页' in window.text
    assert '第 364 页' in window.text


def test_never_expands_into_another_document_even_with_identical_names():
    chunks = [chunk(0, 'PRIVATE OUTSIDE', document='outside'),
              chunk(0, 'Selected evidence.', document='selected'),
              chunk(1, 'Selected continuation.', document='selected')]
    windows = build_context_windows([chunks[1], chunks[0]], chunks,
                                    document_ids={'selected'})
    assert len(windows) == 1
    assert 'PRIVATE OUTSIDE' not in windows[0].text
    assert windows[0].chunk_ids == ('selected:0', 'selected:1')


def test_overlapping_ranked_hits_are_not_repeated_as_separate_sources():
    chunks = [chunk(0, 'The complete first paragraph.'),
              chunk(1, 'The complete next paragraph.'),
              chunk(2, 'A distant page.', 700)]
    windows = build_context_windows([chunks[0], chunks[1]], chunks)
    assert len(windows) == 1
    assert windows[0].text.count('The complete next paragraph.') == 1


def test_removes_exact_text_overlap_between_adjacent_chunks_on_the_same_page():
    repeated = 'a substantial performance improvement'
    chunks = [chunk(0, f'Only publish after {repeated}'),
              chunk(1, f'{repeated} has been demonstrated.')]
    text = build_context_windows([chunks[0]], chunks)[0].text
    assert text.count(repeated) == 1
    assert f'{repeated} has been demonstrated.' in text


def test_preserves_repeated_short_words_and_cross_page_text():
    chunks = [chunk(0, 'This is a test.'), chunk(1, 'test. Another test.', 122)]
    text = build_context_windows([chunks[0]], chunks)[0].text
    assert 'This is a test.' in text
    assert 'test. Another test.' in text


def test_budget_is_hard_and_never_cuts_an_anchor_or_continuation_mid_string():
    chunks = [chunk(0, 'FIRST_COMPLETE_SENTENCE. ' * 5),
              chunk(1, 'ANCHOR_COMPLETE_SENTENCE. ' * 5),
              chunk(2, 'LAST_COMPLETE_SENTENCE. ' * 5)]
    windows = build_context_windows([chunks[1]], chunks, max_chars=190, window_chars=190)
    assert sum(len(w.text) for w in windows) <= 190
    assert len(windows) == 1
    assert chunks[1].text in windows[0].text
    for c in chunks:
        if c.chunk_id in windows[0].chunk_ids:
            assert c.text in windows[0].text


def test_nearest_context_fits_before_farther_paragraphs_and_no_pdf_page_gap_is_bridged():
    chunks = [chunk(0, 'OLD PAGE CONTENT', 4),
              chunk(1, 'ANCHOR ' * 15, 121),
              chunk(2, 'NEAREST CONTINUATION.', 121),
              chunk(3, 'FAR END ' * 20, 121),
              chunk(4, 'FUTURE PAGE CONTENT', 300)]
    window = build_context_windows([chunks[1]], chunks, max_chars=220, window_chars=220)[0]
    assert 'NEAREST CONTINUATION.' in window.text
    assert 'OLD PAGE CONTENT' not in window.text
    assert 'FUTURE PAGE CONTENT' not in window.text


def test_non_pdf_documents_expand_locally_without_copying_the_whole_document():
    chunks = [chunk(i, f'Paragraph {i}.', page=None) for i in range(20)]
    window = build_context_windows([chunks[10]], chunks)[0]
    assert set(window.chunk_ids) == {'book:9', 'book:10', 'book:11'}
    assert window.page_numbers == ()
    assert window.page_number is None and window.page_end is None
    assert '第 ' not in window.text


def test_missing_snapshot_anchor_falls_back_to_its_original_evidence():
    anchor = chunk(5, 'Standalone evidence.', 8)
    window = build_context_windows([anchor], [])[0]
    assert anchor.text in window.text
    assert window.chunk_ids == (anchor.chunk_id,)


@pytest.mark.parametrize('option', ['max_chars', 'window_chars'])
def test_rejects_non_positive_budgets(option):
    with pytest.raises(ValueError):
        build_context_windows([], [], **{option: 0})


def test_an_anchor_larger_than_the_budget_is_not_silently_truncated():
    assert build_context_windows([chunk(0, 'LONG TEXT')], [], max_chars=3) == []


def test_reserves_room_for_later_ranked_hits_before_expanding_the_first_window():
    chunks = [chunk(0, 'FIRST ANCHOR. ' * 6, 1),
              chunk(1, 'NEIGHBORING CONTEXT. ' * 6, 1),
              chunk(2, 'SECOND ANCHOR. ' * 6, 20)]
    windows = build_context_windows(
        [chunks[0], chunks[2]], chunks, max_chars=240, window_chars=240,
    )
    assert [window.anchor for window in windows] == [chunks[0], chunks[2]]
    assert sum(len(window.text) for window in windows) <= 240
    assert 'SECOND ANCHOR.' in windows[1].text


def test_covered_later_anchor_releases_its_budget_without_duplication():
    chunks = [chunk(0, 'FIRST ANCHOR. ' * 4, 1),
              chunk(1, 'SECOND ANCHOR. ' * 4, 1),
              chunk(2, 'THIRD ANCHOR. ' * 4, 20)]
    windows = build_context_windows(
        chunks, chunks, max_chars=210, window_chars=150,
    )
    assert len(windows) == 2
    assert windows[0].chunk_ids == ('book:0', 'book:1')
    assert windows[1].chunk_ids == ('book:2',)
    assert sum(len(window.text) for window in windows) <= 210
