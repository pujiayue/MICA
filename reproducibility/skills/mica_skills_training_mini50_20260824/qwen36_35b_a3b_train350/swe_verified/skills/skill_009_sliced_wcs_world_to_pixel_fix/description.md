# sliced_wcs_world_to_pixel_fix (v1.0)

**Applicable error types**: ['context_ignorance']

## Trigger Keywords

- sliced_wcs
- world_to_pixel
- infinite values
- PC matrix
- fixed world coordinate
- sliced dimension
- reference frame

## Gotchas

- The bug report highlights `world_to_pixel` returning erroneous results (infinite values), but the agent may incorrectly assume the issue is in `pixel_to_world` or output formatting due to debugging steps spent on simple WCS objects.
- The method `world_to_pixel_values` correctly filters world coordinates but fails to adjust the input world coordinates to the reference frame of the sliced WCS. Specifically, it does not account for the fixed world coordinate values of the sliced dimension.
- The underlying WCS expects coordinates in its original reference frame. Omitting the fixed dimensions causes incorrect PC matrix coupling and erroneous infinite results.
- The provided failure context consists of a file view command and a snippet of code showing a ValueError raise. It does not contain any internal probe metrics such as 'attention_to_goal', 'logits_entropy', 'internal state', or 'anomaly score'. According to the skill description, if these metrics are NOT present in the context, the skill is NOT applicable. The context is too brief and lacks the necessary internal state data to verify exploratory stability or context ignorance via probe metrics.

## Analysis Procedure

1. Identify the error type as 'context_ignorance' based on the failure context and the agent's behavior.
2. Inspect the `world_to_pixel_values` method in `astropy/wcs/wcsapi/wrappers/sliced_wcs.py`.
3. Note that the method correctly filters world coordinates but does not adjust the input world coordinates to the reference frame of the sliced WCS.
4. Specifically, check if the method accounts for the fixed world coordinate values of the sliced dimension.
5. If the method does not account for the fixed dimensions, construct a full-dimensional input array by inserting the fixed `world_values` for sliced dimensions before passing it to the underlying WCS.
6. Verify that the underlying WCS expects coordinates in its original reference frame and that omitting the fixed dimensions causes incorrect PC matrix coupling and erroneous infinite results.
7. Apply the fix and validate the outcome.

## Tool Calls

get_attention_to_goal, get_logits_entropy

## Success Criteria

The agent successfully identifies the root cause as the failure to adjust input world coordinates to the reference frame of the sliced WCS, specifically by not accounting for the fixed world coordinate values of the sliced dimension. The agent proposes a fix that constructs a full-dimensional input array by inserting the fixed `world_values` for sliced dimensions before passing it to the underlying WCS. The fix is validated to resolve the infinite values issue in `world_to_pixel`.

