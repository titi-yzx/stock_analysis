import logging
import time
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Callable
import smtplib
from email.mime.text import MimeText
from email.mime.multipart import MimeMultipart
import requests
import json
import threading
from collections import deque
import warnings
warnings.filterwarnings('ignore')

from stock_analysis.config.config_manager import ConfigManager
from stock_analysis.data.data_fetcher import EnhancedDataFetcher
from stock_analysis.data.database import StockDatabase

class RealTimeDragonMonitor:
    """专业实时龙头监控系统 - 支持多维度监控和智能预警"""
    
    def __init__(self, config: ConfigManager, data_fetcher: EnhancedDataFetcher):
        self.config = config
        self.data_fetcher = data_fetcher
        self.logger = logging.getLogger(__name__)
        
        # 监控配置
        self.monitor_config = self.config.get('monitoring', {})
        self.alert_threshold = self.monitor_config.get('alert_threshold', 0.7)
        self.check_interval = self.monitor_config.get('check_interval', 60)  # 秒
        self.max_retries = self.monitor_config.get('max_retries', 3)
        
        # 监控状态
        self.is_monitoring = False
        self.monitor_thread = None
        self.monitored_stocks = {}
        self.alert_history = deque(maxlen=100)  # 保存最近100条警报
        
        # 性能统计
        self.stats = {
            'total_checks': 0,
            'alerts_triggered': 0,
            'last_check_time': None,
            'errors_count': 0
        }
        
        # 初始化数据库
        self.db_manager = StockDatabase(config)
        
        self.logger.info("实时龙头监控系统初始化完成")

    def start_monitoring(self, dragon_stocks: List[Dict[str, Any]]):
        """开始监控龙头股票"""
        if self.is_monitoring:
            self.logger.warning("监控已经在运行中")
            return False
        
        try:
            # 更新监控股票列表
            self._update_monitored_stocks(dragon_stocks)
            
            # 启动监控线程
            self.is_monitoring = True
            self.monitor_thread = threading.Thread(
                target=self._monitoring_loop, 
                daemon=True,
                name="DragonMonitor"
            )
            self.monitor_thread.start()
            
            self.logger.info(f"开始监控 {len(dragon_stocks)} 只龙头股票")
            return True
            
        except Exception as e:
            self.logger.error(f"启动监控失败: {e}")
            return False

    def stop_monitoring(self):
        """停止监控"""
        self.is_monitoring = False
        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=5)
        
        self.logger.info("龙头监控已停止")

    def _monitoring_loop(self):
        """监控主循环"""
        self.logger.info("监控循环开始运行")
        
        consecutive_errors = 0
        max_consecutive_errors = 5
        
        while self.is_monitoring:
            try:
                # 检查是否在交易时间
                if not self._is_trading_time():
                    time.sleep(300)  # 非交易时间等待5分钟
                    continue
                
                # 执行监控检查
                self._perform_monitoring_cycle()
                
                # 重置连续错误计数
                consecutive_errors = 0
                
                # 等待下一个检查周期
                time.sleep(self.check_interval)
                
            except Exception as e:
                consecutive_errors += 1
                self.stats['errors_count'] += 1
                self.logger.error(f"监控循环发生错误 (连续错误: {consecutive_errors}): {e}")
                
                if consecutive_errors >= max_consecutive_errors:
                    self.logger.error("连续错误过多，暂停监控")
                    time.sleep(300)  # 暂停5分钟
                    consecutive_errors = 0

    def _is_trading_time(self) -> bool:
        """判断当前是否在交易时间"""
        now = datetime.now()
        
        # 检查是否为交易日
        if now.weekday() >= 5:  # 周六、周日
            return False
        
        # A股交易时间
        morning_start = now.replace(hour=9, minute=30, second=0, microsecond=0)
        morning_end = now.replace(hour=11, minute=30, second=0, microsecond=0)
        afternoon_start = now.replace(hour=13, minute=0, second=0, microsecond=0)
        afternoon_end = now.replace(hour=15, minute=0, second=0, microsecond=0)
        
        return (morning_start <= now <= morning_end) or (afternoon_start <= now <= afternoon_end)

    def _perform_monitoring_cycle(self):
        """执行监控周期"""
        cycle_start = datetime.now()
        self.stats['last_check_time'] = cycle_start
        
        alerts_in_cycle = []
        
        for stock_code, stock_info in self.monitored_stocks.items():
            try:
                # 获取实时数据
                realtime_data = self.data_fetcher.get_realtime_data(stock_code)
                if not realtime_data:
                    continue
                
                # 检查警报条件
                alerts = self._check_comprehensive_alert_conditions(realtime_data, stock_info)
                
                if alerts:
                    alerts_in_cycle.extend(alerts)
                    self._handle_alerts(alerts, stock_info, realtime_data)
                
                # 更新监控状态
                self._update_stock_monitoring_status(stock_code, realtime_data)
                
                # 性能统计
                self.stats['total_checks'] += 1
                
            except Exception as e:
                self.logger.warning(f"监控股票 {stock_code} 失败: {e}")
                continue
        
        # 记录周期统计
        if alerts_in_cycle:
            self.stats['alerts_triggered'] += len(alerts_in_cycle)
            self.logger.info(f"监控周期完成: 检查 {len(self.monitored_stocks)} 只股票, 触发 {len(alerts_in_cycle)} 个警报")
        
        # 控制请求频率，避免过于频繁
        cycle_duration = (datetime.now() - cycle_start).total_seconds()
        if cycle_duration < self.check_interval:
            time.sleep(self.check_interval - cycle_duration)

    def _check_comprehensive_alert_conditions(self, realtime_data: Dict[str, Any], 
                                            stock_info: Dict[str, Any]) -> List[Dict[str, Any]]:
        """检查综合警报条件"""
        alerts = []
        
        try:
            # 1. 价格突破警报
            price_alert = self._check_price_breakout(realtime_data, stock_info)
            if price_alert:
                alerts.append(price_alert)
            
            # 2. 成交量异常警报
            volume_alert = self._check_volume_anomaly(realtime_data, stock_info)
            if volume_alert:
                alerts.append(volume_alert)
            
            # 3. 资金流向警报
            capital_alert = self._check_capital_flow(realtime_data, stock_info)
            if capital_alert:
                alerts.append(capital_alert)
            
            # 4. 技术指标警报
            technical_alert = self._check_technical_indicators(realtime_data, stock_info)
            if technical_alert:
                alerts.append(technical_alert)
            
            # 5. 波动率警报
            volatility_alert = self._check_volatility_spike(realtime_data, stock_info)
            if volatility_alert:
                alerts.append(volatility_alert)
            
            # 6. 相对强度警报
            strength_alert = self._check_relative_strength(realtime_data, stock_info)
            if strength_alert:
                alerts.append(strength_alert)
            
        except Exception as e:
            self.logger.warning(f"检查警报条件失败 {stock_info.get('code', '')}: {e}")
        
        return alerts

    def _check_price_breakout(self, realtime_data: Dict[str, Any], 
                            stock_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """检查价格突破"""
        try:
            current_price = realtime_data.get('price', 0)
            pre_close = realtime_data.get('pre_close', current_price)
            high = realtime_data.get('high', current_price)
            low = realtime_data.get('low', current_price)
            
            # 计算关键价格位
            resistance_level = stock_info.get('resistance_level', pre_close * 1.05)
            support_level = stock_info.get('support_level', pre_close * 0.95)
            
            alert = None
            
            # 突破阻力位
            if current_price >= resistance_level:
                alert = {
                    'type': 'PRICE_BREAKOUT',
                    'level': 'HIGH',
                    'message': f"价格突破阻力位 {resistance_level:.2f}，当前 {current_price:.2f}",
                    'current_price': current_price,
                    'threshold': resistance_level,
                    'importance': 'HIGH'
                }
            
            # 跌破支撑位
            elif current_price <= support_level:
                alert = {
                    'type': 'PRICE_BREAKDOWN',
                    'level': 'HIGH',
                    'message': f"价格跌破支撑位 {support_level:.2f}，当前 {current_price:.2f}",
                    'current_price': current_price,
                    'threshold': support_level,
                    'importance': 'HIGH'
                }
            
            # 接近关键点位
            elif abs(current_price - resistance_level) / resistance_level < 0.01:
                alert = {
                    'type': 'PRICE_APPROACHING',
                    'level': 'MEDIUM',
                    'message': f"价格接近阻力位 {resistance_level:.2f}，当前 {current_price:.2f}",
                    'current_price': current_price,
                    'threshold': resistance_level,
                    'importance': 'MEDIUM'
                }
            
            return alert
            
        except Exception as e:
            self.logger.debug(f"检查价格突破失败: {e}")
            return None

    def _check_volume_anomaly(self, realtime_data: Dict[str, Any], 
                            stock_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """检查成交量异常"""
        try:
            current_volume = realtime_data.get('volume', 0)
            avg_volume = stock_info.get('avg_volume', current_volume)
            
            if avg_volume == 0:
                return None
            
            volume_ratio = current_volume / avg_volume
            
            alert = None
            
            if volume_ratio > 3.0:
                alert = {
                    'type': 'VOLUME_SURGE',
                    'level': 'HIGH',
                    'message': f"成交量异常放大 {volume_ratio:.1f}倍",
                    'volume_ratio': volume_ratio,
                    'current_volume': current_volume,
                    'avg_volume': avg_volume,
                    'importance': 'HIGH'
                }
            elif volume_ratio > 2.0:
                alert = {
                    'type': 'VOLUME_INCREASE',
                    'level': 'MEDIUM',
                    'message': f"成交量显著增加 {volume_ratio:.1f}倍",
                    'volume_ratio': volume_ratio,
                    'current_volume': current_volume,
                    'avg_volume': avg_volume,
                    'importance': 'MEDIUM'
                }
            
            return alert
            
        except Exception as e:
            self.logger.debug(f"检查成交量异常失败: {e}")
            return None

    def _check_capital_flow(self, realtime_data: Dict[str, Any], 
                          stock_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """检查资金流向"""
        try:
            # 获取资金流数据（这里简化处理，实际应从数据源获取）
            main_net_inflow = realtime_data.get('main_net_inflow', 0)
            total_flow = realtime_data.get('total_flow', 0)
            
            alert = None
            
            # 主力资金大幅流入
            if main_net_inflow > 10000000:  # 1000万
                alert = {
                    'type': 'CAPITAL_INFLOW',
                    'level': 'HIGH',
                    'message': f"主力资金大幅流入 {main_net_inflow/10000:.0f}万元",
                    'net_inflow': main_net_inflow,
                    'importance': 'HIGH'
                }
            
            # 主力资金大幅流出
            elif main_net_inflow < -10000000:  # -1000万
                alert = {
                    'type': 'CAPITAL_OUTFLOW',
                    'level': 'HIGH',
                    'message': f"主力资金大幅流出 {abs(main_net_inflow)/10000:.0f}万元",
                    'net_inflow': main_net_inflow,
                    'importance': 'HIGH'
                }
            
            return alert
            
        except Exception as e:
            self.logger.debug(f"检查资金流向失败: {e}")
            return None

    def _check_technical_indicators(self, realtime_data: Dict[str, Any], 
                                  stock_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """检查技术指标"""
        try:
            # 获取技术指标（这里简化处理）
            rsi = realtime_data.get('rsi', 50)
            macd = realtime_data.get('macd', 0)
            kdj = realtime_data.get('kdj', {})
            
            alerts = []
            
            # RSI超买超卖
            if rsi > 80:
                alerts.append({
                    'type': 'RSI_OVERBOUGHT',
                    'level': 'MEDIUM',
                    'message': f"RSI超买 {rsi:.1f}",
                    'rsi': rsi,
                    'importance': 'MEDIUM'
                })
            elif rsi < 20:
                alerts.append({
                    'type': 'RSI_OVERSOLD',
                    'level': 'MEDIUM',
                    'message': f"RSI超卖 {rsi:.1f}",
                    'rsi': rsi,
                    'importance': 'MEDIUM'
                })
            
            # MACD信号
            if macd > 0.1:
                alerts.append({
                    'type': 'MACD_BULLISH',
                    'level': 'LOW',
                    'message': f"MACD金叉信号 {macd:.3f}",
                    'macd': macd,
                    'importance': 'LOW'
                })
            elif macd < -0.1:
                alerts.append({
                    'type': 'MACD_BEARISH',
                    'level': 'LOW',
                    'message': f"MACD死叉信号 {macd:.3f}",
                    'macd': macd,
                    'importance': 'LOW'
                })
            
            return alerts[0] if alerts else None
            
        except Exception as e:
            self.logger.debug(f"检查技术指标失败: {e}")
            return None

    def _check_volatility_spike(self, realtime_data: Dict[str, Any], 
                              stock_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """检查波动率飙升"""
        try:
            amplitude = realtime_data.get('amplitude', 0)  # 振幅
            avg_amplitude = stock_info.get('avg_amplitude', 3.0)  # 平均振幅3%
            
            alert = None
            
            if amplitude > avg_amplitude * 2:
                alert = {
                    'type': 'VOLATILITY_SPIKE',
                    'level': 'MEDIUM',
                    'message': f"波动率异常飙升 {amplitude:.1f}% (平均{avg_amplitude:.1f}%)",
                    'amplitude': amplitude,
                    'avg_amplitude': avg_amplitude,
                    'importance': 'MEDIUM'
                }
            
            return alert
            
        except Exception as e:
            self.logger.debug(f"检查波动率失败: {e}")
            return None

    def _check_relative_strength(self, realtime_data: Dict[str, Any], 
                               stock_info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """检查相对强度"""
        try:
            pct_change = realtime_data.get('pct_change', 0)
            index_pct_change = realtime_data.get('index_pct_change', 0)  # 指数涨跌幅
            
            relative_strength = pct_change - index_pct_change
            
            alert = None
            
            if relative_strength > 3.0:  # 相对指数强势3%
                alert = {
                    'type': 'RELATIVE_STRENGTH',
                    'level': 'MEDIUM',
                    'message': f"相对强度突出 {relative_strength:.1f}%",
                    'relative_strength': relative_strength,
                    'stock_change': pct_change,
                    'index_change': index_pct_change,
                    'importance': 'MEDIUM'
                }
            elif relative_strength < -3.0:  # 相对指数弱势3%
                alert = {
                    'type': 'RELATIVE_WEAKNESS',
                    'level': 'MEDIUM',
                    'message': f"相对弱势明显 {relative_strength:.1f}%",
                    'relative_strength': relative_strength,
                    'stock_change': pct_change,
                    'index_change': index_pct_change,
                    'importance': 'MEDIUM'
                }
            
            return alert
            
        except Exception as e:
            self.logger.debug(f"检查相对强度失败: {e}")
            return None

    def _handle_alerts(self, alerts: List[Dict[str, Any]], 
                     stock_info: Dict[str, Any], 
                     realtime_data: Dict[str, Any]):
        """处理警报"""
        for alert in alerts:
            try:
                # 完善警报信息
                alert['stock_code'] = stock_info.get('code')
                alert['stock_name'] = stock_info.get('name')
                alert['timestamp'] = datetime.now().isoformat()
                alert['realtime_data'] = {
                    'price': realtime_data.get('price'),
                    'pct_change': realtime_data.get('pct_change'),
                    'volume': realtime_data.get('volume')
                }
                
                # 记录警报历史
                self.alert_history.append(alert)
                
                # 发送警报
                self._send_alert(alert)
                
                # 记录到数据库
                self._log_alert_to_database(alert)
                
                self.logger.info(f"警报触发: {stock_info.get('name')} - {alert['message']}")
                
            except Exception as e:
                self.logger.error(f"处理警报失败: {e}")

    def _send_alert(self, alert: Dict[str, Any]):
        """发送警报"""
        try:
            alert_methods = self.monitor_config.get('alert_methods', ['log'])
            
            for method in alert_methods:
                if method == 'log':
                    self._send_log_alert(alert)
                elif method == 'email':
                    self._send_email_alert(alert)
                elif method == 'webhook':
                    self._send_webhook_alert(alert)
                # 可以扩展其他通知方式：短信、微信等
                    
        except Exception as e:
            self.logger.error(f"发送警报失败: {e}")

    def _send_log_alert(self, alert: Dict[str, Any]):
        """发送日志警报"""
        log_message = (
            f"🚨 龙头监控警报 🚨\n"
            f"股票: {alert.get('stock_name')} ({alert.get('stock_code')})\n"
            f"类型: {alert.get('type')}\n"
            f"级别: {alert.get('level')}\n"
            f"信息: {alert.get('message')}\n"
            f"时间: {alert.get('timestamp')}\n"
        )
        
        if alert.get('importance') == 'HIGH':
            self.logger.critical(log_message)
        elif alert.get('importance') == 'MEDIUM':
            self.logger.warning(log_message)
        else:
            self.logger.info(log_message)

    def _send_email_alert(self, alert: Dict[str, Any]):
        """发送邮件警报"""
        try:
            email_config = self.monitor_config.get('email', {})
            if not email_config.get('enabled', False):
                return
            
            # 邮件配置
            smtp_server = email_config.get('smtp_server')
            smtp_port = email_config.get('smtp_port', 587)
            username = email_config.get('username')
            password = email_config.get('password')
            to_email = email_config.get('to_email')
            
            if not all([smtp_server, username, password, to_email]):
                self.logger.warning("邮件配置不完整，跳过邮件发送")
                return
            
            # 创建邮件
            subject = f"龙头监控警报 - {alert.get('stock_name')} - {alert.get('type')}"
            
            body = f"""
            <h2>🚨 龙头监控警报 🚨</h2>
            <table border="1" style="border-collapse: collapse; width: 100%;">
                <tr><th>字段</th><th>值</th></tr>
                <tr><td>股票代码</td><td>{alert.get('stock_code')}</td></tr>
                <tr><td>股票名称</td><td>{alert.get('stock_name')}</td></tr>
                <tr><td>警报类型</td><td>{alert.get('type')}</td></tr>
                <tr><td>警报级别</td><td>{alert.get('level')}</td></tr>
                <tr><td>警报信息</td><td>{alert.get('message')}</td></tr>
                <tr><td>当前价格</td><td>{alert.get('realtime_data', {}).get('price', 'N/A')}</td></tr>
                <tr><td>涨跌幅</td><td>{alert.get('realtime_data', {}).get('pct_change', 'N/A')}%</td></tr>
                <tr><td>触发时间</td><td>{alert.get('timestamp')}</td></tr>
            </table>
            """
            
            msg = MimeMultipart()
            msg['From'] = username
            msg['To'] = to_email
            msg['Subject'] = subject
            msg.attach(MimeText(body, 'html'))
            
            # 发送邮件
            server = smtplib.SMTP(smtp_server, smtp_port)
            server.starttls()
            server.login(username, password)
            server.send_message(msg)
            server.quit()
            
            self.logger.info(f"邮件警报已发送: {alert.get('stock_name')}")
            
        except Exception as e:
            self.logger.error(f"发送邮件警报失败: {e}")

    def _send_webhook_alert(self, alert: Dict[str, Any]):
        """发送Webhook警报"""
        try:
            webhook_config = self.monitor_config.get('webhook', {})
            if not webhook_config.get('enabled', False):
                return
            
            webhook_url = webhook_config.get('url')
            if not webhook_url:
                return
            
            # 准备数据
            payload = {
                'alert': alert,
                'timestamp': datetime.now().isoformat(),
                'system': 'DragonMonitor'
            }
            
            # 发送请求
            response = requests.post(
                webhook_url,
                json=payload,
                headers={'Content-Type': 'application/json'},
                timeout=10
            )
            
            if response.status_code == 200:
                self.logger.debug(f"Webhook警报发送成功: {alert.get('stock_name')}")
            else:
                self.logger.warning(f"Webhook警报发送失败: {response.status_code}")
                
        except Exception as e:
            self.logger.error(f"发送Webhook警报失败: {e}")

    def _log_alert_to_database(self, alert: Dict[str, Any]):
        """记录警报到数据库"""
        try:
            # 这里可以扩展将警报记录到数据库
            # 暂时使用日志记录
            pass
        except Exception as e:
            self.logger.error(f"记录警报到数据库失败: {e}")

    def _update_monitored_stocks(self, dragon_stocks: List[Dict[str, Any]]):
        """更新监控股票列表"""
        self.monitored_stocks.clear()
        
        for stock in dragon_stocks:
            stock_code = stock.get('代码')
            if stock_code:
                self.monitored_stocks[stock_code] = {
                    'code': stock_code,
                    'name': stock.get('名称', ''),
                    'dragon_type': stock.get('类型', ''),
                    'score': stock.get('得分', 0),
                    'industry': stock.get('行业', ''),
                    'resistance_level': stock.get('最新价', 0) * 1.05,  # 简单计算阻力位
                    'support_level': stock.get('最新价', 0) * 0.95,    # 简单计算支撑位
                    'avg_volume': stock.get('avg_volume', 0),
                    'avg_amplitude': 3.0  # 默认平均振幅3%
                }

    def _update_stock_monitoring_status(self, stock_code: str, realtime_data: Dict[str, Any]):
        """更新股票监控状态"""
        if stock_code in self.monitored_stocks:
            # 更新最新价格等信息
            self.monitored_stocks[stock_code].update({
                'last_price': realtime_data.get('price'),
                'last_update': datetime.now(),
                'last_pct_change': realtime_data.get('pct_change')
            })

    def get_monitoring_status(self) -> Dict[str, Any]:
        """获取监控状态"""
        return {
            'is_monitoring': self.is_monitoring,
            'monitored_stocks_count': len(self.monitored_stocks),
            'stats': self.stats.copy(),
            'recent_alerts': list(self.alert_history)[-10:],  # 最近10条警报
            'current_time': datetime.now().isoformat()
        }

    def add_custom_alert_rule(self, stock_code: str, 
                            condition: Callable[[Dict, Dict], bool],
                            alert_template: Dict[str, Any]):
        """添加自定义警报规则"""
        # 这里可以实现自定义警报规则的添加
        # 在实际应用中，可以扩展这个功能
        pass

    def set_alert_threshold(self, alert_type: str, threshold: float):
        """设置警报阈值"""
        # 这里可以实现动态调整警报阈值
        pass

    def export_alert_history(self, filename: str = None) -> str:
        """导出警报历史"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"alert_history_{timestamp}.json"
        
        try:
            alert_data = {
                'export_time': datetime.now().isoformat(),
                'total_alerts': len(self.alert_history),
                'alerts': list(self.alert_history)
            }
            
            output_dir = self.config.get('report.output_directory', 'reports')
            os.makedirs(output_dir, exist_ok=True)
            filepath = os.path.join(output_dir, filename)
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(alert_data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"警报历史已导出: {filepath}")
            return filepath
            
        except Exception as e:
            self.logger.error(f"导出警报历史失败: {e}")
            return ""

# 使用示例
def start_realtime_monitoring(dragon_stocks: List[Dict[str, Any]]):
    """启动实时监控示例"""
    config = ConfigManager.get_instance()
    data_fetcher = EnhancedDataFetcher(config)
    
    monitor = RealTimeDragonMonitor(config, data_fetcher)
    
    # 启动监控
    success = monitor.start_monitoring(dragon_stocks)
    
    if success:
        print("实时监控已启动")
        
        # 监控运行状态
        try:
            while True:
                time.sleep(60)
                status = monitor.get_monitoring_status()
                print(f"监控状态: {status['monitored_stocks_count']}只股票, "
                      f"警报: {status['stats']['alerts_triggered']}次")
                      
        except KeyboardInterrupt:
            print("\n停止监控...")
            monitor.stop_monitoring()
    
    return monitor

if __name__ == "__main__":
    # 测试用的龙头股票列表
    test_dragon_stocks = [
        {'代码': '000001', '名称': '平安银行', '类型': '空间龙', '得分': 85.5, '最新价': 15.32},
        {'代码': '000858', '名称': '五粮液', '类型': '中军龙', '得分': 78.2, '最新价': 185.60},
        # 添加更多测试股票...
    ]
    
    start_realtime_monitoring(test_dragon_stocks)