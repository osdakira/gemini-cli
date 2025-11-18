/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import type { Stream } from '@ibm-cloud/watsonx-ai';
import { WatsonXAI } from '@ibm-cloud/watsonx-ai';
import { IamAuthenticator } from 'ibm-cloud-sdk-core';
import { getValidatedWatsonxCredentials } from './watsonxAuthProvider.js';
import { convertGeminiParamsToWatsonx } from './paramsConverter.js';
import {
  convertWatsonxResponseToGemini,
  convertWatsonxStreamChunkToGemini,
} from './responseConverter.js';
import { ToolCallsAccumulator } from './toolCallsAccumulator.js';
import type { ContentGenerator } from '../core/contentGenerator.js';
import { watsonxLogger } from './fileLogger.js';
import {
  FinishReason,
  type GenerateContentParameters,
  type GenerateContentResponse,
} from '@google/genai';

type TextChatParams = Parameters<InstanceType<typeof WatsonXAI>['textChat']>[0];

/**
 * Watsonx SDK のラッパークラス
 * Gemini CLI の ContentGenerator インターフェースに合わせて設計
 */
export class WatsonxClientAdapter implements ContentGenerator {
  private readonly client: WatsonXAI;
  private readonly projectId: string;

  constructor() {
    const credentials = getValidatedWatsonxCredentials();

    this.projectId = credentials.projectId;

    const authenticator = new IamAuthenticator({ apikey: credentials.apiKey });
    this.client = WatsonXAI.newInstance({
      version: '2024-05-31',
      authenticator,
      serviceUrl: credentials.url,
    });
  }

  async generateContent(
    params: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<GenerateContentResponse> {
    const watsonxParams: TextChatParams = convertGeminiParamsToWatsonx(
      params,
      this.projectId,
    );

    const response: WatsonXAI.Response<WatsonXAI.TextChatResponse> =
      await this.client.textChat(watsonxParams);

    // Watsonx SDK response: { result: TextChatResponse, status, statusText, headers }
    return convertWatsonxResponseToGemini(response.result);
  }

  /**
   * ストリーミング生成 (ContentGenerator インターフェースに合わせて実装)
   */
  async generateContentStream(
    params: GenerateContentParameters,
    _userPromptId: string,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const watsonxParams: TextChatParams = convertGeminiParamsToWatsonx(
      params,
      this.projectId,
    );

    try {
      const stream: Stream<string> =
        await this.client.textChatStream(watsonxParams);

      async function* generator() {
        const toolCallsAcc = new ToolCallsAccumulator();

        for await (const chunk of stream) {
          // watsonxLogger.debug(`Stream chunk: ${JSON.stringify(chunk)}`);

          if (!chunk.startsWith('data: ')) {
            continue;
          }

          const jsonStr = chunk.substring(6).trim();
          const chatResponse: WatsonXAI.TextChatStreamResponse =
            JSON.parse(jsonStr);
          watsonxLogger.debug(
            `chatResponse: ${JSON.stringify(chatResponse, null, 2)}`,
          );

          // delta contentを取得
          const choices = chatResponse.choices;
          const deltaToolCalls = choices[0]?.delta?.tool_calls;
          const finishReason = choices[0]?.finish_reason;

          // tool_callsを累積
          if (deltaToolCalls && deltaToolCalls.length > 0) {
            toolCallsAcc.addChunk(deltaToolCalls);
          }

          // finish_reason が 'tool_calls' の場合、累積完了
          if (finishReason === 'tool_calls') {
            toolCallsAcc.markComplete();

            const functionCalls = toolCallsAcc.getCompletedCalls();
            if (functionCalls.length > 0) {
              watsonxLogger.debug(
                `Yielding completed tool calls: ${JSON.stringify(functionCalls, null, 2)}`,
              );

              // tool_callsを含むGeminiレスポンスを直接作成
              const geminiChunk: GenerateContentResponse = {
                candidates: [
                  {
                    content: {
                      role: 'model',
                      parts: functionCalls.map((fc) => ({ functionCall: fc })),
                    },
                    finishReason: FinishReason.STOP,
                  },
                ],
                usageMetadata: undefined,
                modelVersion: chatResponse.model_id || 'unknown',
                responseId: chatResponse.id || new Date().toISOString(),
                text: undefined,
                data: undefined,
                functionCalls,
                executableCode: undefined,
                codeExecutionResult: undefined,
              };

              yield geminiChunk;
            }

            // アキュムレータをクリア
            toolCallsAcc.clear();
          } else {
            // tool_callsを含むチャンクは累積中のためスキップ
            if (deltaToolCalls && deltaToolCalls.length > 0) {
              watsonxLogger.debug(
                'Accumulating tool calls, skipping chunk conversion',
              );
              continue;
            }

            // テキストコンテンツのみの通常チャンク処理
            const geminiChunk = convertWatsonxStreamChunkToGemini(chatResponse);

            if (geminiChunk) {
              yield geminiChunk;
            }
          }
        }
      }

      return generator();
    } catch (error) {
      watsonxLogger.error(`Stream error: ${error}`);
      throw new Error(`Watsonx streaming failed: ${error}`);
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
    watsonxLogger.debug('countTokens called');

    const input =
      typeof params['input'] === 'string'
        ? params['input']
        : typeof params['prompt'] === 'string'
          ? params['prompt']
          : JSON.stringify(params['input'] ?? params['prompt'] ?? '');

    // params.modelが指定されていない場合のフォールバック
    const modelId = params.model || 'ibm/granite-3-8b-instruct';

    try {
      const response = await this.client.tokenizeText({
        modelId,
        input,
        projectId: this.projectId,
      });

      const tokenCount = response.result.result.token_count;
      watsonxLogger.debug(`Token count: ${tokenCount}`);

      return {
        totalTokens: tokenCount,
      };
    } catch (error) {
      watsonxLogger.error(`Error counting tokens: ${error}`);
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
