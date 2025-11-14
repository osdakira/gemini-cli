/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import { WatsonXAI } from '@ibm-cloud/watsonx-ai';
import { IamAuthenticator } from 'ibm-cloud-sdk-core';
import {
  getWatsonxCredentials,
  validateWatsonxCredentials,
} from './watsonxAuthProvider.js';
import * as fs from 'node:fs';
import type { ContentGenerator } from '../core/contentGenerator.js';

const LOG_FILE = '/tmp/watsonx-debug.log';
const log = (msg: string) => {
  const timestamp = new Date().toISOString();
  try {
    fs.appendFileSync(LOG_FILE, `[${timestamp}] ${msg}\n`);
  } catch (_err) {
    // Ignore file write errors
  }
};

/**
 * Watsonx SDK のラッパークラス
 * Gemini CLI の ContentGenerator インターフェースに合わせて設計
 */
export class WatsonxClientAdapter implements ContentGenerator {
  private client: WatsonXAI;
  private defaultProjectId: string;
  private defaultModelId: string = 'ibm/granite-3-8b-instruct';

  constructor() {
    log('[Watsonx Debug] Constructor called');
    const credentials = getWatsonxCredentials();
    validateWatsonxCredentials(credentials);

    this.defaultProjectId = credentials.projectId ?? '';

    const authenticator = new IamAuthenticator({
      apikey: credentials.apiKey ?? '',
    });
    this.client = WatsonXAI.newInstance({
      version: '2024-05-31',
      authenticator,
      serviceUrl: credentials.url,
    });
    log(
      `[Watsonx Debug] Client initialized with projectId: ${this.defaultProjectId}`,
    );
  }

  /**
   * Gemini thinkingBudget を Watsonx reasoningEffort にマッピング
   * thinkingBudget の値に基づいて適切な reasoningEffort を返す
   */
  private mapThinkingBudgetToReasoningEffort(
    thinkingBudget: number,
  ): 'low' | 'medium' | 'high' {
    // thinkingBudget の範囲に応じて reasoningEffort をマッピング
    if (thinkingBudget <= 512) {
      return 'low';
    } else if (thinkingBudget <= 2048) {
      return 'medium';
    } else {
      return 'high';
    }
  }

  /**
   * Gemini tools 形式を Watsonx tools 形式に変換
   */
  private convertGeminiToolsToWatsonx(geminiTools: any[]): any[] {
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
   * Watsonx tool_calls を Gemini functionCall 形式に変換
   */
  private convertWatsonxToolCallsToGemini(toolCalls: any[]): any[] {
    return toolCalls.map((toolCall: any) => ({
      functionCall: {
        name: toolCall.function?.name || '',
        args: toolCall.function?.arguments
          ? typeof toolCall.function.arguments === 'string'
            ? JSON.parse(toolCall.function.arguments)
            : toolCall.function.arguments
          : {},
      },
    }));
  }

  /**
   * テキスト生成 (ContentGenerator の generateContent に対応)
   */
  async generateContent(params: any, _userPromptId: string): Promise<any> {
    log(
      `[Watsonx Debug] generateContent params: ${JSON.stringify(params, null, 2)}`,
    );

    const messages = [
      { role: 'system', content: params['config']['systemInstruction'] },
      ...params['contents'].map((x: any) => ({
        role: x['role'],
        content: x['parts'].map((p: any) => p['text']).join(''),
      })),
    ];

    // Gemini のパラメータを Watsonx にマッピング
    const config = params['config'] || {};

    // Gemini の未サポートパラメータをログに記録
    if (config['responseJsonSchema']) {
      log(
        `[Watsonx Debug] responseJsonSchema detailed schema is not fully supported by Watsonx API. Using simplified json_object mode instead.`,
      );
    }

    // Gemini thinkingConfig を Watsonx パラメータにマッピング
    const thinkingConfig = config['thinkingConfig'];
    const includeReasoning =
      thinkingConfig?.includeThoughts !== undefined
        ? thinkingConfig.includeThoughts
        : undefined;
    const reasoningEffort =
      thinkingConfig?.thinkingBudget !== undefined
        ? this.mapThinkingBudgetToReasoningEffort(thinkingConfig.thinkingBudget)
        : undefined;

    if (thinkingConfig) {
      log(
        `[Watsonx Debug] Mapping thinkingConfig: includeReasoning=${includeReasoning}, reasoningEffort=${reasoningEffort}`,
      );
    }

    // Gemini tools を Watsonx tools 形式に変換
    const watsonxTools = params['tools']
      ? this.convertGeminiToolsToWatsonx(params['tools'])
      : undefined;

    if (watsonxTools) {
      log(
        `[Watsonx Debug] Converted ${watsonxTools.length} tools for Watsonx API`,
      );
    }

    const watsonxParams = {
      modelId: this.defaultModelId,
      projectId: this.defaultProjectId,
      messages,
      temperature: config['temperature'],
      topP: config['topP'],
      maxTokens: config['maxOutputTokens'],
      // thinking パラメータを追加
      ...(includeReasoning !== undefined && { includeReasoning }),
      ...(reasoningEffort !== undefined && { reasoningEffort }),
      // tools パラメータを追加
      ...(watsonxTools && { tools: watsonxTools }),
      // Watsonx では responseFormat で JSON モードを指定
      ...(config['responseMimeType'] === 'application/json' && {
        responseFormat: { type: 'json_object' },
      }),
    };

    // topK は Watsonx の TextChatParams ではサポートされていない
    if (config['topK'] !== undefined) {
      log(
        `[Watsonx Debug] topK parameter is not supported in Watsonx TextChatParams and will be ignored: ${config['topK']}`,
      );
    }

    log(
      `[Watsonx Debug] generateContent watsonxParams: ${JSON.stringify(watsonxParams, null, 2)}`,
    );

    const response = await this.client.textChat(watsonxParams);

    // log(`[Watsonx Debug] watsonxParams: ${JSON.stringify(watsonxParams)}`);
    // const response = await this.client.generateText(watsonxParams);
    log(`[Watsonx Debug] Raw response: ${JSON.stringify(response, null, 2)}`);

    // Watsonx SDK response: { result: TextChatResponse, status, statusText, headers }
    const textChatResponse = response.result;
    const firstChoice = textChatResponse.choices?.[0];
    const messageText = firstChoice?.message?.content ?? '';
    const toolCalls = firstChoice?.message?.tool_calls;

    // Watsonx → Gemini 形式に変換
    const parts: any[] = [];

    // テキストコンテンツがある場合
    if (messageText) {
      parts.push({ text: messageText });
    }

    // tool_calls がある場合は functionCall に変換
    if (toolCalls && toolCalls.length > 0) {
      const functionCalls = this.convertWatsonxToolCallsToGemini(toolCalls);
      parts.push(...functionCalls);
    }

    const geminiResponse = {
      candidates: [
        {
          content: {
            role: 'model',
            parts: parts.length > 0 ? parts : [{ text: '' }],
          },
          finishReason: firstChoice?.finish_reason?.toUpperCase() ?? 'UNKNOWN',
        },
      ],
      usageMeta: {
        totalTokenCount:
          (textChatResponse.usage?.prompt_tokens ?? 0) +
          (textChatResponse.usage?.completion_tokens ?? 0),
        promptTokenCount: textChatResponse.usage?.prompt_tokens ?? 0,
        candidatesTokenCount: textChatResponse.usage?.completion_tokens ?? 0,
      },
      modelVersion: textChatResponse.model_id ?? 'unknown',
      responseId: textChatResponse.created_at ?? new Date().toISOString(),
    };

    log(
      `[Watsonx Debug] Transformed response: ${JSON.stringify(geminiResponse, null, 2)}`,
    );
    return geminiResponse;
  }

  /**
   * ストリーミング生成 (ContentGenerator インターフェースに合わせて実装)
   */
  async generateContentStream(
    params: any,
    _userPromptId: string,
  ): Promise<AsyncGenerator<any>> {
    log(
      `[Watsonx Debug] generateContentStream params: ${JSON.stringify(params, null, 2)}`,
    );

    // generateContent と同じメッセージ変換ロジックを使用
    const messages = [
      { role: 'system', content: params['config']['systemInstruction'] },
      ...params['contents'].map((x: any) => ({
        role: x['role'],
        content: x['parts'].map((p: any) => p['text']).join(''),
      })),
    ];

    // Gemini のパラメータを Watsonx にマッピング
    const config = params['config'] || {};

    // Gemini の未サポートパラメータをログに記録
    if (config['responseJsonSchema']) {
      log(
        `[Watsonx Debug] responseJsonSchema detailed schema is not fully supported by Watsonx API. Using simplified json_object mode instead.`,
      );
    }

    // Gemini thinkingConfig を Watsonx パラメータにマッピング
    const thinkingConfig = config['thinkingConfig'];
    const includeReasoning =
      thinkingConfig?.includeThoughts !== undefined
        ? thinkingConfig.includeThoughts
        : undefined;
    const reasoningEffort =
      thinkingConfig?.thinkingBudget !== undefined
        ? this.mapThinkingBudgetToReasoningEffort(thinkingConfig.thinkingBudget)
        : undefined;

    if (thinkingConfig) {
      log(
        `[Watsonx Debug] Mapping thinkingConfig: includeReasoning=${includeReasoning}, reasoningEffort=${reasoningEffort}`,
      );
    }

    // Gemini tools を Watsonx tools 形式に変換
    const watsonxTools = params['tools']
      ? this.convertGeminiToolsToWatsonx(params['tools'])
      : undefined;

    if (watsonxTools) {
      log(
        `[Watsonx Debug] Converted ${watsonxTools.length} tools for Watsonx API`,
      );
    }

    const watsonxParams = {
      modelId: this.defaultModelId,
      projectId: this.defaultProjectId,
      messages,
      temperature: config['temperature'],
      topP: config['topP'],
      maxTokens: config['maxOutputTokens'],
      // thinking パラメータを追加
      ...(includeReasoning !== undefined && { includeReasoning }),
      ...(reasoningEffort !== undefined && { reasoningEffort }),
      // tools パラメータを追加
      ...(watsonxTools && { tools: watsonxTools }),
      // Watsonx では responseFormat で JSON モードを指定
      ...(config['responseMimeType'] === 'application/json' && {
        responseFormat: { type: 'json_object' },
      }),
    };

    // topK は Watsonx の TextChatParams ではサポートされていない
    if (config['topK'] !== undefined) {
      log(
        `[Watsonx Debug] topK parameter is not supported in Watsonx TextChatParams and will be ignored: ${config['topK']}`,
      );
    }

    log(
      `[Watsonx Debug] generateContentStream watsonxParams: ${JSON.stringify(watsonxParams, null, 2)}`,
    );

    try {
      // Watsonx SDK の textChatStream を使用
      const stream = await this.client.textChatStream(watsonxParams);
      // eslint-disable-next-line @typescript-eslint/no-this-alias
      const self = this;

      async function* generator() {
        for await (const chunk of stream) {
          log(`[Watsonx Debug] Stream chunk: ${JSON.stringify(chunk)}`);

          // Watsonx SDK は SSE 形式の文字列を返す場合がある
          let chatResponse: any;

          if (typeof chunk === 'string') {
            // SSE 形式のパース
            if (chunk.startsWith('data: ')) {
              try {
                const jsonStr = chunk.substring(6).trim();
                if (jsonStr && jsonStr !== '[DONE]') {
                  chatResponse = JSON.parse(jsonStr);
                  log(
                    `[Watsonx Debug] Parsed SSE data: ${JSON.stringify(chatResponse)}`,
                  );
                }
              } catch (e) {
                log(`[Watsonx Debug] Failed to parse SSE chunk: ${e}`);
                continue;
              }
            } else {
              // id: や event: などのメタデータ行はスキップ
              continue;
            }
          } else {
            // オブジェクト形式の場合
            chatResponse = (chunk as any).result ?? chunk;
          }

          if (!chatResponse) {
            continue;
          }

          const firstChoice = chatResponse.choices?.[0];

          // choices が空の場合でも usage 情報がある場合は最終チャンクとして処理
          if (!firstChoice && chatResponse.usage) {
            log(`[Watsonx Debug] Final chunk with usage info only`);
            yield {
              candidates: [
                {
                  content: {
                    role: 'model',
                    parts: [{ text: '' }],
                  },
                  finishReason: 'STOP',
                },
              ],
              usageMeta: {
                totalTokenCount:
                  (chatResponse.usage.prompt_tokens ?? 0) +
                  (chatResponse.usage.completion_tokens ?? 0),
                promptTokenCount: chatResponse.usage.prompt_tokens ?? 0,
                candidatesTokenCount: chatResponse.usage.completion_tokens ?? 0,
              },
              modelVersion:
                chatResponse.model ?? chatResponse.model_id ?? 'unknown',
              responseId:
                chatResponse.id ??
                chatResponse.created_at ??
                new Date().toISOString(),
            };
            continue;
          }

          if (firstChoice) {
            // delta.content または message.content を取得
            const deltaContent =
              firstChoice.delta?.content ?? firstChoice.message?.content;

            // tool_calls の処理も追加
            const toolCalls =
              firstChoice.delta?.tool_calls || firstChoice.message?.tool_calls;

            // deltaContent が存在するか、toolCalls が存在する場合に yield
            // 空文字列でも yield する（ストリーミング中の状態更新のため）
            const parts: any[] = [];

            if (deltaContent !== undefined && deltaContent !== null) {
              parts.push({ text: deltaContent });
            }

            if (toolCalls && toolCalls.length > 0) {
              const functionCalls =
                self.convertWatsonxToolCallsToGemini(toolCalls);
              parts.push(...functionCalls);
            }

            // parts が空でも、finish_reason がある場合は yield
            if (parts.length > 0 || firstChoice.finish_reason) {
              yield {
                candidates: [
                  {
                    content: {
                      role: 'model',
                      parts: parts.length > 0 ? parts : [{ text: '' }],
                    },
                    finishReason:
                      firstChoice.finish_reason?.toUpperCase() ??
                      'NOT_FINISHED',
                  },
                ],
                usageMeta: chatResponse.usage
                  ? {
                      totalTokenCount:
                        (chatResponse.usage.prompt_tokens ?? 0) +
                        (chatResponse.usage.completion_tokens ?? 0),
                      promptTokenCount: chatResponse.usage.prompt_tokens ?? 0,
                      candidatesTokenCount:
                        chatResponse.usage.completion_tokens ?? 0,
                    }
                  : undefined,
                modelVersion:
                  chatResponse.model ?? chatResponse.model_id ?? 'unknown',
                responseId:
                  chatResponse.id ??
                  chatResponse.created_at ??
                  new Date().toISOString(),
              };
            }
          }
        }
      }
      return generator();
    } catch (error) {
      log(
        `[Watsonx Debug] Stream error, falling back to non-streaming: ${error}`,
      );
      // ストリーミングに失敗した場合は非ストリーミングにフォールバック
      // generateContent と同じロジックを使用
      const response = await this.client.textChat(watsonxParams);
      const textChatResponse = response.result;
      const firstChoice = textChatResponse.choices?.[0];
      const messageText = firstChoice?.message?.content ?? '';

      async function* generator() {
        yield {
          candidates: [
            {
              content: {
                role: 'model',
                parts: [{ text: messageText }],
              },
              finishReason:
                firstChoice?.finish_reason?.toUpperCase() ?? 'UNKNOWN',
            },
          ],
          usageMeta: {
            totalTokenCount:
              (textChatResponse.usage?.prompt_tokens ?? 0) +
              (textChatResponse.usage?.completion_tokens ?? 0),
            promptTokenCount: textChatResponse.usage?.prompt_tokens ?? 0,
            candidatesTokenCount:
              textChatResponse.usage?.completion_tokens ?? 0,
          },
          modelVersion: textChatResponse.model_id ?? 'unknown',
          responseId: textChatResponse.created_at ?? new Date().toISOString(),
        };
      }
      return generator();
    }
  }

  /**
   * Watsonx のモデル一覧を取得
   */
  async listModels(): Promise<any> {
    return this.client.listFoundationModelSpecs();
  }

  /**
   * トークンカウント (ContentGenerator インターフェースに合わせて実装)
   */
  async countTokens(params: any): Promise<any> {
    log('[Watsonx Debug] countTokens called');

    const input =
      typeof params['input'] === 'string'
        ? params['input']
        : typeof params['prompt'] === 'string'
          ? params['prompt']
          : JSON.stringify(params['input'] ?? params['prompt'] ?? '');

    try {
      const response = await this.client.tokenizeText({
        modelId: this.defaultModelId,
        input,
        projectId: this.defaultProjectId,
      });

      const tokenCount = response.result.result.token_count;
      log(`[Watsonx Debug] Token count: ${tokenCount}`);

      return {
        totalTokens: tokenCount,
      };
    } catch (error) {
      log(`[Watsonx Debug] Error counting tokens: ${error}`);
      return {
        totalTokens: 0,
      };
    }
  }

  /**
   * エンベディング (ContentGenerator インターフェースに合わせて実装)
   * Watsonx SDK には embedContent 機能がないため、ダミーを返します
   */
  async embedContent(_params: any): Promise<any> {
    return {
      embeddings: {
        values: [],
      },
    };
  }
}

// Made with Bob
