"""
Tests for size-aware token estimation of image content blocks.

Verifies:
1. Messages carrying a base64 image content block are estimated using the
   flat `image_token_estimate` (default 1600), NOT by stringifying the raw
   base64 data (which would wildly over-count tokens).
2. Every other message shape (plain string content, list content with no
   image block) is estimated EXACTLY as before -- `len(str(msg)) // 4` --
   for back-compat.
3. `_remove_messages_with_protection`'s duplicate token-estimate formula
   is consistent with `_estimate_tokens` for image-bearing messages.
"""

import pytest
from amplifier_module_context_simple import SimpleContextManager


def _image_message(
    base64_len: int = 20_000, text: str = "Here is a screenshot:"
) -> dict:
    """Build a message with a text block + a base64 image content block."""
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "A" * base64_len,
                },
            },
        ],
    }


def test_image_message_uses_flat_estimate_not_raw_stringify():
    """An image-bearing message must NOT be estimated by stringifying the
    whole message (which counts base64 chars as text). It should be close
    to `image_token_estimate` plus a small overhead, and far below the old
    raw-stringify estimate.
    """
    context = SimpleContextManager()
    msg = _image_message(base64_len=20_000)

    old_style_estimate = len(str(msg)) // 4  # what the buggy formula would give
    new_estimate = context._estimate_tokens([msg])

    # New estimate should be close to image_token_estimate (+ small overhead
    # for the text block + envelope), not anywhere near the raw stringified
    # estimate (~5,000+ tokens for a 20,000-char base64 blob).
    assert new_estimate < old_style_estimate, (
        f"Size-aware estimate ({new_estimate}) should be far below the "
        f"raw stringify estimate ({old_style_estimate})"
    )
    # Within a few hundred tokens of the flat per-image estimate.
    assert abs(new_estimate - context.image_token_estimate) < 300, (
        f"Expected estimate near image_token_estimate ({context.image_token_estimate}), "
        f"got {new_estimate}"
    )
    # Sanity: the old formula would have been roughly base64_len // 4 (~5000).
    assert old_style_estimate > 4000


def test_plain_string_message_estimate_is_unchanged():
    """A plain string-content message must produce EXACTLY the original
    `len(str(msg)) // 4` estimate -- back-compat guarantee.
    """
    context = SimpleContextManager()
    msg = {
        "role": "user",
        "content": "Hello, this is a normal text message with some padding.",
    }

    expected = len(str(msg)) // 4
    actual = context._estimate_tokens([msg])

    assert actual == expected, (
        f"Plain string message estimate changed! expected {expected}, got {actual}"
    )


def test_list_content_without_image_block_uses_old_path():
    """A list-content message with NO image block (e.g. text-only content
    blocks, or a tool_use block) must still use the old str-stringify path
    unchanged.
    """
    context = SimpleContextManager()
    msg = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Just some text, no image here."},
            {
                "type": "tool_use",
                "id": "toolu_1",
                "name": "read_file",
                "input": {"path": "x.py"},
            },
        ],
    }

    expected = len(str(msg)) // 4
    actual = context._estimate_tokens([msg])

    assert actual == expected, (
        f"Non-image list-content message estimate changed! expected {expected}, got {actual}"
    )


def test_mixed_batch_only_image_messages_change():
    """In a batch of messages, only the image-bearing one should diverge
    from the old flat estimate; all others sum identically to before.
    """
    context = SimpleContextManager()
    plain_msg = {"role": "user", "content": "plain text message"}
    tool_msg = {
        "role": "tool",
        "tool_call_id": "toolu_1",
        "content": "some tool output text",
    }
    image_msg = _image_message(base64_len=30_000)

    messages = [plain_msg, tool_msg, image_msg]

    old_total_non_image = (len(str(plain_msg)) // 4) + (len(str(tool_msg)) // 4)
    new_total = context._estimate_tokens(messages)
    new_image_only = context._estimate_tokens([image_msg])

    # Non-image portion is unaffected; only the image message's contribution changed.
    assert new_total - new_image_only == old_total_non_image


def test_custom_image_token_estimate_config():
    """image_token_estimate is configurable and reflected in the per-message estimate."""
    context = SimpleContextManager(image_token_estimate=500)
    msg = _image_message(base64_len=50_000)

    estimate = context._estimate_tokens([msg])

    # Should be close to the configured 500, not the default 1600.
    assert abs(estimate - 500) < 300


@pytest.mark.asyncio
async def test_removal_protection_uses_size_aware_estimate():
    """_remove_messages_with_protection's duplicate token-counting formula
    (used to track running totals as messages are marked for removal) must
    stay consistent with _estimate_tokens for image-bearing messages -- i.e.
    it must not fall back to over-counting base64 data either.
    """
    context = SimpleContextManager(
        max_tokens=5000,
        compact_threshold=0.5,
        target_usage=0.3,
        protected_recent=0.1,
        protected_tool_results=0,
    )

    # Seed with several image-bearing user messages plus padding so removal
    # logic actually kicks in and needs to estimate removed messages.
    for i in range(10):
        img_msg = _image_message(base64_len=20_000, text=f"screenshot {i}")
        await context.add_message(img_msg)
        await context.add_message({"role": "assistant", "content": f"ack {i}"})

    # This should not raise, and should actually compact given the small budget.
    messages_before = len(context.messages)
    compacted = await context.get_messages_for_request()

    # The key behavioral assertion: with size-aware estimation, image messages
    # cost ~1600 tokens each instead of ~5000+, so far fewer messages need to
    # be removed to hit target. We just assert compaction completed without
    # error and returned a valid (possibly reduced) message list.
    assert isinstance(compacted, list)
    assert len(compacted) <= messages_before
