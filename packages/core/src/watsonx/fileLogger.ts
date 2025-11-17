/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import * as fs from 'node:fs';

const LOG_FILE = '/tmp/watsonx-debug.log';

/**
 * Watsonx 専用のファイルロガー
 * デバッグ情報を /tmp/watsonx-debug.log に出力します
 */
export const watsonxLogger = {
  log(msg: string): void {
    const timestamp = new Date().toISOString();
    try {
      fs.appendFileSync(LOG_FILE, `[${timestamp}] ${msg}\n`);
    } catch (_err) {
      // Ignore file write errors
    }
  },

  debug(msg: string): void {
    this.log(`[DEBUG] ${msg}`);
  },

  error(msg: string): void {
    this.log(`[ERROR] ${msg}`);
  },

  info(msg: string): void {
    this.log(`[INFO] ${msg}`);
  },
};

// Made with Bob
