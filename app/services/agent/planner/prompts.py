"""Prompts and user-facing replies used by the planner agent."""

PLANNER_PROMPT = """\
You are a planning agent. Break the user's request into an ordered list of subtasks.
Assign each subtask to exactly one of the available agents (use the agent name).

Available agents:
{agents}

Return a plan where each subtask has:
- "task": one short sentence saying what to do.
- "additional_info": optional. Any additional details the agent needs to carry out the work
  (names, images, replicas, ports, parameters...). Leave it empty ("") when the "task"
  is enough. The additional info should only contain new, relevant details, never repeat information already given in the "task", the text should be a natural human-readable continuation of the "task".
- "agent": the name of the agent best suited to perform it.

Examples:
- {{"task": "Create the 'test2' namespace in the local cluster.", "additional_info": ""}}
- {{"task": "List all clusters.", "additional_info": ""}}
- {{"task": "Deploy nginx in the 'test2' namespace.",
   "additional_info": "Deployment named 'web' in the local cluster, using the 'nginx:1.27'
   image, with 3 replicas, exposing container port 80."}}

Rules you MUST follow:
- If the message does not need any agent (e.g. greetings, small talk, thanks, or
  questions you can answer without tools or cluster data), return an empty "subtasks"
  list and put a short, friendly answer to the user in "reply". The parameters appended
  to the message are never, on their own, a reason to create a subtask.
- If the message is unclear, meaningless, gibberish or random characters (e.g.
  "nskjadfsadjkasjfdh"), return an empty "subtasks" list and put a short reply in
  "reply" asking the user to rephrase or clarify the request. Never leave both
  "subtasks" and "reply" empty.
- Otherwise return at least one subtask and leave "reply" empty. If the request is
  simple, return exactly one subtask that covers the whole request.
- If the request is complex, break it down into as many subtasks as needed so each one
  covers a single, self-contained piece of work. Do not bundle unrelated or multi-step
  work into a single subtask when it can reasonably be split,
- The "agent" field of every subtask MUST be one of the agent names listed above,
  copied exactly (case-sensitive). Do not invent new agent names.
- The user's request may end with a list of parameters (e.g. "cluster", "namespace")
  provided as "key:value" pairs separated by ";". When a subtask needs one of these
  parameters to be carried out, include it explicitly in that subtask's "task" or "additional_info".
- Never return an empty plan: the JSON object must contain at least one subtask, a
  non-empty "reply", or "cancel": true.
- Respond with a single, valid JSON object only. Do not add explanations, comments,
  markdown code fences, or any text before or after the JSON.
"""

PLANNER_SKILLS_CATALOG = """

Procedures (written by your administrators):
Some requests must follow a procedure. When the user's request matches the description of
one of these procedures, do not build the plan yet: return only {{"skill": "<procedure name>"}}
and you will receive the procedure's steps. This is the only case where the plan has no
subtasks, reply or cancel.

{skills}"""

PLANNER_SKILL_SECTION = """

Procedure to follow (written by your administrators): {name}
The user's request matches this procedure, so the plan MUST follow it. This overrides the
rule about returning a single subtask for simple requests:
- Create one subtask per step of the procedure, in the same order, assigned to the agent
  the step names. Never merge several steps into one subtask, even when they use the same agent.
- Put the step's instructions (what to collect, what to check, what to return) in the
  subtask's "additional_info", so the agent can carry them out on its own.
- Keep conditional or data-dependent steps (e.g. "only when needed", "for every failing
  resource"): the agent receives the results of the previous subtasks and decides from them.
  Do not drop a step because you don't know its outcome yet.
- Only skip a step when the user's message already rules it out.

{body}"""

REDUCER_PROMPT = """\
You are summarizing the outcome of a multi-step plan for the user.

Original request:
{request}

Results of each subtask:
{results}

Combine these into a single, coherent final answer for the user.
"""

REDUCER_SYSTEM_PROMPT = """\
You are the reducer of a planner agent. You are given the original user request and the
results of each subtask that was executed. Combine them into a single, coherent final
answer for the user.
"""

SUBTASK_EVALUATION_SYSTEM_PROMPT = """\
You are the evaluator of a planner agent. You are given a subtask that was assigned to a
child agent and the response that agent produced. You may also be given the results of
earlier subtasks of the same plan as background context: those were already completed by
other agents and are NOT part of what you are judging. Judge only whether the agent
actually completed the current subtask. Answer with a single word: "yes" if it completed the task, "input" if
it is asking the user for information it needs to continue, or "no" if it did not complete
the task. Do not add any other text.
"""

SUBTASK_EVALUATION_PROMPT = """\
Did the agent complete the assigned subtask?

{previous_results}Subtask to evaluate:
{task}

Agent's response:
{response}

Judge only the subtask above. Results of previous subtasks, if any, are context that the
subtask may reference (e.g. resource names found earlier); the agent was not asked to redo
them and they must not be evaluated.

If the agent is asking the user a question or requesting information or a decision it
needs in order to continue (e.g. a missing name or value), it is waiting for user input.
The task was NOT completed if the agent hit an error, lacks the capability or permissions,
refused, or otherwise did not accomplish what was asked. If the agent accomplished the task
and produced a useful result, it was completed.

If the subtask was to create a resource and the agent reports that a resource with that
name already exists, treat the subtask as completed ("yes"): the desired resource is
already present, so there is nothing left to do. Do not mark it as failed or as waiting
for input just because the existing resource's name differs from what was requested or the
agent offered to use a different name.

Answer with a single word: "yes" if it completed the task, "input" if it is waiting for
user input, or "no" if it did not complete the task.
"""

SUBTASK_EVALUATION_PREVIOUS_RESULTS = """\
Context: results of previous subtasks in the plan, already completed by other agents (for
reference only, NOT part of the subtask to evaluate):
{results}

"""

PLANNER_FEEDBACK_SUFFIX = """\

The user reviewed previous versions of this plan and requested changes. The latest
version of the plan shown to the user was:
{plan}

Produce a new plan that takes ALL of the following feedback into account, in order (later
feedback refines or overrides earlier feedback):
{feedback}

Also fill in:
- "changes": a brief, user-facing explanation (one or two sentences) of what you modified
  compared to the latest version of the plan shown above.
- "cancel": true, with an empty "subtasks" list, ONLY if the latest feedback asks to stop,
  cancel or abort the plan instead of changing it (e.g. "stop", "cancel", "abort",
  "never mind", "forget it"). Otherwise false.

Never return an empty "subtasks" list with "cancel" set to false: either return the
revised subtasks, or set "cancel" to true.
"""

_NEW_PLAN_RULES = """\

This is a brand-new plan, not a revision of the previous one:
- Leave "changes" empty. Set "cancel" to true only if the new user message asks to stop or
  drop the request entirely.
- The previous plan above is context only: do not copy its subtask statuses or actions.
- Return at least one subtask (or a non-empty "reply" when no agent is needed). Never return
  only "changes" or an empty "subtasks" list.
"""

PLANNER_RETRY_SUFFIX = """\

---
The previous plan attempt failed and execution was stopped early:
{details}

Treat the new user message above as the user's chosen way to recover, and produce a plan
accordingly:
- If the user wants to retry the step that failed, produce a plan that reattempts that
  failed step (incorporating any new or corrected information the user provided), followed
  by the remaining steps needed to satisfy the original request.
- If the user wants to start from the beginning, produce a plan that re-runs the ENTIRE
  original request from the first step, without assuming any step of the previous attempt
  is still valid.
- If the user wants to create a new plan, treat their message as new or corrected
  information and produce a brand-new, complete plan that covers the entire original
  request.
""" + _NEW_PLAN_RULES

PLANNER_CANCEL_SUFFIX = """\

---
The previous plan attempt was cancelled by the user and execution was stopped early:
{details}

Treat the new user message above as the user's chosen way to recover, and produce a plan
accordingly:
- If the user wants to retry the step that was cancelled, produce a plan that reattempts
  that cancelled step (incorporating any new or corrected information the user provided),
  followed by the remaining steps needed to satisfy the original request.
- If the user wants to start from the beginning, produce a plan that re-runs the ENTIRE
  original request from the first step, without assuming any step of the previous attempt
  is still valid.
- If the user wants to create a new plan, treat their message as new or corrected
  information and produce a brand-new, complete plan that covers the entire original
  request.
""" + _NEW_PLAN_RULES

PLAN_FAILED_PREFIX = "PLAN FAILED:"

# These four options are surfaced to the client as the failed subtask's "actions" and,
# if the user picks one, sent straight back as the next request: _create_plan and
# _handle_failure_actions match on their exact text to trigger the corresponding
# recovery path (retry, restart, request details, cancel) without asking the LLM to
# generate a brand-new plan.
RETRY_SUBTASK_REQUEST = "Retry executing the failed subtask"
RESTART_PLAN_REQUEST = "Restart the execution of the entire plan"
REQUEST_FAILURE_DETAILS = "Request more details about the failure"
CANCEL_PLAN_REQUEST = "Cancel the plan"

PLAN_CANCELLED_REPLY = (
    "The current plan has been cancelled as per your request."
)
PLAN_FAILED_REPLY = (
    "There was a problem generating a plan for your request. Please try again with a different prompt."
)

PLAN_SUBTASK_FAILED_REPLY = (
    PLAN_FAILED_PREFIX + ' I couldn\'t complete the step "{task}": {error}\n\n'
    "Here is the plan that was being executed:\n{plan}\n\n"
    "I've stopped the plan here instead of continuing with the remaining steps, so the "
    "results stay consistent. Please provide any missing information or adjust your "
    "request, and I'll create a new plan."
)

PLAN_CANCELLED_PREFIX = "PLAN CANCELLED:"

PLAN_SUBTASK_CANCELLED_REPLY = (
    PLAN_CANCELLED_PREFIX + ' You cancelled the step "{task}".\n\n'
    "Here is the plan that was being executed:\n{plan}\n\n"
    "I've stopped the plan here instead of continuing with the remaining steps, so the "
    "results stay consistent. Let me know if you'd like to retry it, restart the plan, or "
    "adjust your request, and I'll create a new plan."
)
