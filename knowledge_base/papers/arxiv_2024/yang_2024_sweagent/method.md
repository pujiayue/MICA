# SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering — Method

## Method

**SWE-bench Failure Mode Analysis**:
Based on 100 SWE-bench failures analyzed:
1. Navigation failure (35%): agent browses to wrong directory/file
   → Attention: low attention to file path tokens in issue description
2. Edit location error (25%): finds right file but edits wrong function/line
   → Logits: high entropy when selecting line numbers
3. Test mismatch (20%): fix passes some tests but breaks others
   → Planning failure: agent doesn't check test coverage
4. Environment setup (15%): dependency issues, import errors
   → Knowledge retrieval failure: agent doesn't know correct package
5. Stuck in loop (5%): agent retries same approach
   → Copy suppression failure

**MICA Calibration**:
SWE-bench failure distribution informs prior probability for each error type.
When error_type is uncertain, default priors: navigation (0.35) > edit (0.25) > test (0.20) > env (0.15) > loop (0.05).
