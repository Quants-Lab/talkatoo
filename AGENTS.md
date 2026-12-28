# Working on Talkatoo

Read [CONTRIBUTING.md](CONTRIBUTING.md) for test selection and release checks.
State the expected result before editing. Keep a short record of what you ran.

## Ownership

- The integration lead assigns work from one base commit and owns the pull request, merge and Jira updates. Use separate branches and Git worktrees for concurrent edits. Give each file one writer.
- The coding agent implements the change and tests affected behavior.
- The research agent checks sources and benchmarks against the same revision. Identify assumptions and measurements separately.
- The documentation agent checks commands, examples and links against the combined change. Write for developers who have only the public repository.

Use [Humanizer](https://github.com/blader/humanizer/blob/897c4c2d4ba6af94e842382c0a1df9fea419e121/SKILL.md) when editing prose and [Ponytail](https://github.com/DietrichGebert/ponytail/blob/c01848810e995f356b91dfcf5d1d24fa8c5dda67/skills/ponytail/SKILL.md) when reviewing scope. Preserve exact commands, sources and the limits of each measurement.

## Integration

1. Find the matching ticket in the Talkatoo Jira space. Record progress, blockers and decisions there. Reconcile missed updates when resuming work. Use a real ticket key in the pull request title when one exists. Keep private URLs and notes out of GitHub.
2. Combine the changes and inspect the diff. Use the prepared Windows checkout for reviewed GPU tests. Worktrees omit environments, models and audio. Run GPU tests serially. Never run unreviewed external changes on the workstation.
3. Compare observed results to the acceptance criteria. Record evidence in the pull request. Investigate failures and rerun affected checks if the base or branch changes. A missing required result blocks the merge.
4. For authorized project work, the integration lead merges the tested revision once all required checks pass. No additional owner review is needed. Release publication is separate.
5. Verify the merged revision and the Jira link. Close the ticket only when its acceptance criteria are met. Track follow-up work separately. Before removing a worktree, check for uncommitted files and confirm its changes are preserved.
