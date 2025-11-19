/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import type {
  GenerateContentConfig,
  GenerateContentParameters,
  ToolListUnion,
} from '@google/genai';
import { watsonxLogger } from './fileLogger.js';

import type { WatsonXAI } from '@ibm-cloud/watsonx-ai';
type TextChatParams = Parameters<InstanceType<typeof WatsonXAI>['textChat']>[0];

/**
 * Gemini モデル名を Watsonx モデル名にマッピング
 * Gemini CLI で使用されるモデル名を Watsonx.ai の実際のモデル ID に変換します
 */
export function mapGeminiModelToWatsonx(geminiModel: string): string {
  const modelMap: Record<string, string> = {
    // Gemini Flash Lite モデル
    'gemini-2.5-flash-lite': 'ibm/granite-3-3-8b-instruct',
    // Gemini Flash モデル
    'gemini-2.5-flash': 'ibm/granite-3-3-8b-instruct',
    // Gemini Pro モデル
    'gemini-2.5-pro': 'openai/gpt-oss-120b',
    // 必要に応じて他のマッピングを追加
  };

  const mappedModel = modelMap[geminiModel];
  if (mappedModel) {
    watsonxLogger.debug(
      `Mapped Gemini model '${geminiModel}' to Watsonx model '${mappedModel}'`,
    );
    return mappedModel;
  }

  // マッピングが存在しない場合は元のモデル名をそのまま使用
  watsonxLogger.debug(
    `No mapping found for model '${geminiModel}', using as-is`,
  );
  return geminiModel;
}

/**
 * Gemini params を Watsonx params に変換
 */
export function convertGeminiParamsToWatsonx(
  params: GenerateContentParameters,
  projectId: string,
): TextChatParams {
  // watsonxLogger.debug(
  //   `Converting Gemini params to Watsonx: ${JSON.stringify(params, null, 2)}`,
  // );

  const { config: config1, ...withoutConfig } = params;
  const { systemInstruction: _, ...withoutsystemInstruction } = config1 ?? {};
  const debug1 = {
    config: withoutsystemInstruction,
    ...withoutConfig,
  };
  watsonxLogger.debug(`Request messages: ${JSON.stringify(debug1, null, 2)}`);

  const config: GenerateContentConfig = params.config || {};

  const thinkingConfig = config.thinkingConfig;
  const includeReasoning = thinkingConfig?.includeThoughts;
  const reasoningEffort = thinkingConfig?.thinkingBudget
    ? mapThinkingBudgetToReasoningEffort(thinkingConfig.thinkingBudget)
    : undefined;

  const watsonxTools = config.tools
    ? convertGeminiToolsToWatsonx(config.tools)
    : undefined;

  const responseFormat =
    config.responseMimeType === 'application/json'
      ? { type: 'json_object' }
      : undefined;

  const watsonxParams: TextChatParams = {
    modelId: mapGeminiModelToWatsonx(params.model),
    projectId,
    messages: buildMessages(params),
    temperature: config.temperature,
    topP: config.topP,
    maxCompletionTokens: config.maxOutputTokens,
    ...(includeReasoning && { includeReasoning }),
    ...(reasoningEffort && { reasoningEffort }),
    ...(watsonxTools && { tools: watsonxTools }),
    ...(responseFormat && { responseFormat }),
  };

  // if (config['topK'] !== undefined) {
  //   watsonxLogger.debug(
  //     `topK parameter is not supported in Watsonx TextChatParams and will be ignored: ${config['topK']}`,
  //   );
  // }

  // watsonxLogger.debug(
  //   `Converted Watsonx params: ${JSON.stringify(watsonxParams, null, 2)}`,
  // );

  const { messages, ...withoutMessages } = watsonxParams;
  const debug = {
    messages: messages.slice(2),
    ...withoutMessages,
  };
  watsonxLogger.debug(`Request messages: ${JSON.stringify(debug, null, 2)}`);

  return watsonxParams;
}

/**
 * Gemini thinkingBudget を Watsonx reasoningEffort にマッピング
 * thinkingBudget の値に基づいて適切な reasoningEffort を返す
 */
export function mapThinkingBudgetToReasoningEffort(
  thinkingBudget: number,
): 'low' | 'medium' | 'high' | undefined {
  // thinkingBudget の範囲に応じて reasoningEffort をマッピング
  if (thinkingBudget === 0) {
    return undefined;
  } else if (thinkingBudget <= 512) {
    return 'low';
  } else if (thinkingBudget <= 24576) {
    return 'medium';
  } else {
    return 'high';
  }
}

/**
 * Gemini tools 形式を Watsonx tools 形式に変換
 */
export function convertGeminiToolsToWatsonx(geminiTools: ToolListUnion): any[] {
  return geminiTools
    .map((tool: any) => {
      const functionDeclarations = tool.functionDeclarations || [];
      return functionDeclarations.map((func: any) => ({
        type: 'function',
        function: {
          name: func.name,
          description: func.description || '',
          parameters: func.parametersJsonSchema || func.parameters || {},
        },
      }));
    })
    .flat();
}

/**
 * Gemini の contents から Watsonx の messages 形式に変換
 */
export function buildMessages(
  params: GenerateContentParameters,
): WatsonXAI.TextChatMessages[] {
  const messages: WatsonXAI.TextChatMessages[] = [];

  if (params.config?.systemInstruction) {
    messages.push({
      role: 'system',
      content: params.config.systemInstruction,
    });
  }

  // ContentListUnionを配列に正規化
  const contentsArray = Array.isArray(params.contents)
    ? params.contents
    : [params.contents];

  messages.push(
    ...contentsArray.map((x: any) => {
      // Geminiの'model'ロールをWatsonx/OpenAIの'assistant'にマッピング
      const role = x.role === 'model' ? 'assistant' : x.role;
      return {
        role,
        content: x.parts.map((p: any) => p.text).join(''),
      };
    }),
  );

  return messages;
}
