import { createInterface } from "node:readline";
import { writeFileSync } from "node:fs";
import {
  createAgentSession, DefaultResourceLoader, ModelRuntime, SessionManager, SettingsManager,
} from "@earendil-works/pi-coding-agent";

const input = createInterface({ input: process.stdin })[Symbol.asyncIterator]();
async function receive() {
  const line = await input.next();
  if (line.done) throw new Error("Python bridge closed");
  return JSON.parse(line.value);
}
async function rpc(method, data) {
  process.stdout.write(JSON.stringify({ method, ...data }) + "\n");
  return receive();
}

async function main() {
  const config = await receive();
  const maxTurns = Number(process.env.ALIVE_LABELER_MAX_TURNS ?? "12");
  if (!Number.isSafeInteger(maxTurns) || maxTurns < 1) throw new Error("invalid turn limit");
  const guided = config.harness === "guided";
  const procedure = config.harness === "procedure";
  const toolLimit = guided || procedure ? 8 : 16;
  let turns = 0;
  let toolOrder = [];
  let omittedViewImageIds = [];
  const contextOmissions = [];
  const modelRequests = [];
  let outputBudgetError;
  const viewImagePlaceholder = "[Earlier view image omitted.]";
  const comparisonContinuation = "Continue with the next step of the procedure.";
  const procedureContinuation = "Continue the procedure: call the next tool.";
  const cwd = process.cwd();
  const manager = SessionManager.inMemory(cwd);
  const settings = SettingsManager.inMemory({
    compaction: { enabled: false }, retry: { enabled: false, provider: { maxRetries: 0 } },
    cacheWarming: "off", codemode: { mode: "off" },
  });
  const runtime = await ModelRuntime.create({
    modelsPath: null, allowModelNetwork: false, refreshOnCreate: false,
    credentials: { async read() {}, async list() { return []; } },
  });
  runtime.registerProvider("alive-labeler", {
    api: "openai-completions", baseUrl: config.url, apiKey: "$ALIVE_LABELER_API_KEY",
    models: [{
      id: config.model, name: config.model, input: ["text", "image"], reasoning: false,
      contextWindow: config.contextWindow, maxTokens: config.maxTokens,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    }],
  });
  const loader = new DefaultResourceLoader({
    cwd, agentDir: cwd, settingsManager: settings, systemPrompt: config.system,
    noExtensions: true, noSkills: true, noPromptTemplates: true, noThemes: true, noContextFiles: true,
    disabledBuiltinExtensions: ["mcp"],
    extensionFactories: [(pi) => {
      pi.on("before_agent_start", () => ({ systemPrompt: config.system }));
      if (config.latestViewOnly) {
        pi.on("context", ({ messages }) => {
          const views = messages.filter((message) =>
            message.role === "toolResult" && ["view_frame", "view_track", "zoom", "detect_falcon"].includes(message.toolName) &&
            message.content.some((part) => part.type === "image"));
          const ids = new Set(views.slice(0, -1).map((message) => message.toolCallId));
          omittedViewImageIds = [...ids];
          return { messages: messages.map((message) =>
            message.role === "toolResult" && ids.has(message.toolCallId)
              ? { ...message, content: message.content.map((part) =>
                part.type === "image" ? { type: "text", text: viewImagePlaceholder } : part) }
              : message) };
        });
      }
      pi.on("message_end", async (event) => {
        if (event.message.role === "assistant" || event.message.role === "toolResult") {
          await rpc("capture");
        }
        if (event.message.role === "assistant") {
          toolOrder = event.message.content.filter((part) => part.type === "toolCall").map((part) => part.id);
        }
        if (event.message.role === "toolResult") {
          const turns_remaining = maxTurns - turns;
          const budget = { turns_remaining };
          if (guided && turns_remaining === 2) {
            budget.next = "Finish with one batched edit to resolve pending boxes and set scene_analysis, then submit.";
          } else if (procedure && turns_remaining <= 2) {
            const finishSteps = config.startWithTools ? "steps 5 and 6" : "steps 6 and 7";
            budget.next = config.procedureFinish === "edit"
              ? `Skip to ${finishSteps}: one edit with set_scene and set_events, then submit.`
              : `Skip to ${finishSteps}: call set_scene and set_events in the same turn, then submit with {}.`;
          }
          return { message: {
            ...event.message,
            content: [...event.message.content, { type: "text", text: JSON.stringify(budget) }],
          } };
        }
        if (event.message.role === "assistant" && event.message.errorMessage) {
          const routeUnavailable = config.provider?.enforce_distillable_text &&
            /no endpoints found|no available provider|no providers available|distillable|distillability/i.test(event.message.errorMessage);
          return { message: {
            ...event.message,
            errorMessage: routeUnavailable ? "Strict teacher route unavailable" : "Model request failed",
          } };
        }
      });
      pi.on("tool_call", (event) => {
        if (turns === 1 && !config.startWithTools) {
          return { block: true, reason: "First describe what you see across the keyframes without tools." };
        }
        if (toolOrder.indexOf(event.toolCallId) >= toolLimit) {
          return { block: true, reason: `Tool limit: at most ${toolLimit} calls per turn.` };
        }
      });
      pi.on("turn_end", async (event) => {
        const result = await rpc("snapshot", { ids: [event.messageEntryId, ...event.toolResultEntryIds] });
        if (!result.ok) throw new Error("Snapshot failed");
      });
    }],
  });
  await loader.reload();
  const { session } = await createAgentSession({
    cwd, agentDir: cwd, resourceLoader: loader, modelRuntime: runtime,
    model: runtime.getModel("alive-labeler", config.model), thinkingLevel: "off",
    sessionManager: manager, settingsManager: settings, noTools: "builtin",
    tools: Object.keys(config.tools),
    customTools: Object.entries(config.tools).map(([name, spec]) => ({
      name, label: name, description: spec.description, parameters: spec.parameters,
      async execute(_id, args) {
        const response = await rpc("tool", { name, args });
        if (!response.ok) throw new Error(response.error);
        const { image, ...result } = response.result;
        return {
          content: [{ type: "text", text: JSON.stringify(result) }, ...(image ? [image] : [])],
          details: undefined,
        };
      },
    })),
  });
  session.agent.toolExecution = "sequential";
  session.agent.onPayload = (payload) => {
    const request = {
      ...payload,
      ...(config.provider ? { provider: config.provider } : {}),
      ...(config.provider && config.sendReasoningControl ? { reasoning: { enabled: false } } : {}),
      ...(config.comparisonOnly ? { reasoning: { effort: "low" } } : {}),
    };
    if (turns === 1 && !config.startWithTools) {
      delete request.tools;
      delete request.tool_choice;
    }
    if (config.comparisonOnly && request.messages.at(-1)?.role === "assistant") {
      request.messages = [...request.messages, { role: "user", content: comparisonContinuation }];
    }
    const maxOutputTokens = request.max_tokens ?? request.max_completion_tokens ?? null;
    const blocked = !Number.isSafeInteger(maxOutputTokens) || maxOutputTokens < 1024;
    const requestBudget = {
      turn: turns,
      ...(request.max_tokens === undefined ? {} : { max_tokens: request.max_tokens }),
      ...(request.max_completion_tokens === undefined ? {} : { max_completion_tokens: request.max_completion_tokens }),
      blocked,
    };
    modelRequests.push(requestBudget);
    if (blocked) {
      outputBudgetError = { turn: turns, maxOutputTokens };
      throw new Error("Fewer than 1024 output tokens available; request not sent.");
    }
    return request;
  };
  const stream = session.agent.streamFunction;
  session.agent.streamFunction = (...args) => {
    if (turns >= maxTurns) throw new Error("Turn limit reached");
    turns += 1;
    if (config.latestViewOnly) contextOmissions.push(omittedViewImageIds);
    return stream(...args);
  };
  const finishTurn = session.agent.finishTurn;
  session.agent.finishTurn = async (turn, signal) => {
    const decision = await finishTurn?.(turn, signal);
    if (turns >= maxTurns || turn.toolResults.some((result) => result.toolName === "submit" && !result.isError)) {
      return { action: "end" };
    }
    const { stopReason, content } = turn.message;
    if (
      procedure && (stopReason === "stop" || stopReason === "length") &&
      content.some((part) => part.type === "text" && part.text.trim()) &&
      content.every((part) => part.type !== "toolCall")
    ) {
      await session.steer(procedureContinuation);
      return { action: "continue" };
    }
    if (turns === 1) return { action: "continue" };
    return decision;
  };
  try {
    await session.prompt(config.prompt, { images: config.images, expandPromptTemplates: false });
  } finally {
    const entries = [manager.getHeader(), ...manager.getBranch()];
    entries[0].annotationSystemPrompt = config.system;
    entries[0].annotationTools = config.tools;
    entries[0].annotationHarness = config.harness;
    entries[0].annotationMaxTokens = config.maxTokens;
    entries[0].annotationContextWindow = config.contextWindow;
    entries[0].annotationModelRequests = modelRequests;
    if (config.comparisonOnly) {
      entries[0].annotationTracePurpose = "comparison_only";
      entries[0].annotationTrainingEligible = false;
      entries[0].annotationAssistantPrefillReplacement = comparisonContinuation;
    }
    if (config.latestViewOnly) {
      entries[0].annotationViewContext = {
        keyframeMaxPixels: config.keyframeMaxPixels,
        placeholder: viewImagePlaceholder,
        omittedToolCallIdsByTurn: contextOmissions,
      };
    }
    writeFileSync(config.sessionFile, entries.map((entry) => JSON.stringify(entry)).join("\n") + "\n");
    session.dispose();
  }
  if (outputBudgetError) {
    process.stdout.write(JSON.stringify({ method: "output_budget_error", ...outputBudgetError }) + "\n");
    return;
  }
  process.stdout.write(JSON.stringify({ method: "done", turns }) + "\n");
}

try {
  await main();
} catch {
  process.stderr.write("Pi annotation session failed.\n");
  process.exitCode = 1;
} finally {
  process.stdin.destroy();
}
