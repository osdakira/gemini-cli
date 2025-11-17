/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import { watsonxLogger } from './fileLogger.js';

/**
 * Gemini params を Watsonx params に変換
 */
export function convertGeminiParamsToWatsonx(
  params: any,
  defaultModelId: string,
  defaultProjectId: string,
): any {
  watsonxLogger.debug(
    `Converting Gemini params to Watsonx: ${JSON.stringify(params, null, 2)}`,
  );

  const config = params['config'] || {};
  const thinkingConfig = config['thinkingConfig'];
  const includeReasoning =
    thinkingConfig?.includeThoughts !== undefined
      ? thinkingConfig.includeThoughts
      : undefined;
  const reasoningEffort =
    thinkingConfig?.thinkingBudget !== undefined
      ? mapThinkingBudgetToReasoningEffort(thinkingConfig.thinkingBudget)
      : undefined;

  const watsonxTools = params['tools']
    ? convertGeminiToolsToWatsonx(params['tools'])
    : undefined;

  const watsonxParams = {
    modelId: defaultModelId,
    projectId: defaultProjectId,
    messages: buildMessages(params),
    temperature: config['temperature'],
    topP: config['topP'],
    maxTokens: config['maxOutputTokens'],
    ...(includeReasoning !== undefined && { includeReasoning }),
    ...(reasoningEffort !== undefined && { reasoningEffort }),
    ...(watsonxTools && { tools: watsonxTools }),
    ...(config['responseMimeType'] === 'application/json' && {
      responseFormat: { type: 'json_object' },
    }),
  };

  if (config['topK'] !== undefined) {
    watsonxLogger.debug(
      `topK parameter is not supported in Watsonx TextChatParams and will be ignored: ${config['topK']}`,
    );
  }

  watsonxLogger.debug(
    `Converted Watsonx params: ${JSON.stringify(watsonxParams, null, 2)}`,
  );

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
export function convertGeminiToolsToWatsonx(geminiTools: any[]): any[] {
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
export function buildMessages(params: any): any[] {
  const messages = [
    { role: 'system', content: params['config']['systemInstruction'] },
    ...params['contents'].map((x: any) => ({
      role: x['role'],
      content: x['parts'].map((p: any) => p['text']).join(''),
    })),
  ];
  return messages;
}
