/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import type { WatsonXAI } from '@ibm-cloud/watsonx-ai';
import type { FunctionCall } from '@google/genai';
import { watsonxLogger } from './fileLogger.js';

/**
 * ストリーミング中のtool_callsを累積するための状態
 */
export interface AccumulatedToolCall {
  id?: string;
  name: string;
  arguments: string;
  complete: boolean;
}

/**
 * tool_callsの累積状態を管理
 */
export class ToolCallsAccumulator {
  private accumulated: Map<number, AccumulatedToolCall> = new Map();

  /**
   * ストリーミングチャンクからtool_callsを追加/更新
   */
  addChunk(toolCalls: WatsonXAI.TextChatToolCall[]): void {
    for (const toolCall of toolCalls) {
      const index = (toolCall as any).index ?? 0;
      const existing = this.accumulated.get(index);

      if (!existing) {
        // 新しいtool_callの開始
        this.accumulated.set(index, {
          id: toolCall.id,
          name: toolCall.function?.name || '',
          arguments: toolCall.function?.arguments || '',
          complete: false,
        });
      } else {
        // 既存のtool_callに追加
        if (toolCall.function?.name) {
          existing.name += toolCall.function.name;
        }
        if (toolCall.function?.arguments) {
          existing.arguments += toolCall.function.arguments;
        }
        if (toolCall.id) {
          existing.id = toolCall.id;
        }
      }
    }
  }

  /**
   * finish_reasonが'tool_calls'の場合、すべてのtool_callsを完了とマーク
   */
  markComplete(): void {
    for (const toolCall of this.accumulated.values()) {
      toolCall.complete = true;
    }
  }

  /**
   * 完了したtool_callsをFunctionCall配列に変換
   */
  getCompletedCalls(): FunctionCall[] {
    const completed: FunctionCall[] = [];

    for (const [index, toolCall] of this.accumulated.entries()) {
      if (!toolCall.complete) {
        continue;
      }

      let parsedArgs = {};
      if (toolCall.arguments) {
        try {
          parsedArgs = JSON.parse(toolCall.arguments);
        } catch (error) {
          watsonxLogger.error(
            `Failed to parse accumulated tool arguments at index ${index}: ${error}, arguments: ${toolCall.arguments}`,
          );
        }
      }

      completed.push({
        id: toolCall.id || `tool-${index}`,
        name: toolCall.name,
        args: parsedArgs,
      });
    }

    return completed;
  }

  /**
   * 完了したtool_callsがあるかチェック
   */
  hasCompletedCalls(): boolean {
    for (const toolCall of this.accumulated.values()) {
      if (toolCall.complete) {
        return true;
      }
    }
    return false;
  }

  /**
   * アキュムレータをクリア
   */
  clear(): void {
    this.accumulated.clear();
  }

  /**
   * デバッグ用: 現在の状態を取得
   */
  getState(): Map<number, AccumulatedToolCall> {
    return new Map(this.accumulated);
  }
}

// Made with Bob
