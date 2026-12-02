# consumers.py
import json
from channels.generic.websocket import AsyncWebsocketConsumer

class ProgressConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        await self.channel_layer.group_add("progress_group", self.channel_name)
        await self.accept()

    async def disconnect(self, close_code):
        await self.channel_layer.group_discard("progress_group", self.channel_name)

    async def send_progress(self, event):
        # Tolerant of incomplete events (2026-11-27): a missing key used to raise KeyError,
        # which killed this socket and with it every tool's progress bar.
        progress = event.get('progress', 0)
        scan_name = event.get('scan_name', '')
        thetype = event.get('type', 'send_progress')
        current = event.get('current', 0)
        total = event.get('total', 0)
        custom_message = event.get('custom_message', '')
        payload = {
            'type': thetype,
            'progress': progress,
            'scan_name': scan_name,
            'total': total,
            'current': current,
            'custom_message': custom_message,
        }
        for extra_key in (
            'run_id',
            'train_loss',
            'val_metrics',
            'best_checkpoint',
            'run_status',
            'timing',  # 'elapsed': staged tool, show time elapsed instead of an ETA
            'resource_tier',  # {level, reason}: "Optimized" capsule (resource-aware tools)
        ):
            if extra_key in event:
                payload[extra_key] = event[extra_key]
        await self.send(text_data=json.dumps(payload))

class FoundationDownloadConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        await self.channel_layer.group_add("ai_models_group", self.channel_name)
        await self.accept()

    async def disconnect(self, close_code):
        await self.channel_layer.group_discard("ai_models_group", self.channel_name)

    async def send_download_progress(self, event):
        await self.send(text_data=json.dumps({
            "type": "download_progress",
            "active": event.get("active"),
            "model_id": event.get("model_id"),
            "filename": event.get("filename"),
            "bytes_done": event.get("bytes_done") or 0,
            "bytes_total": event.get("bytes_total") or 0,
            "error": event.get("error"),
        }))


class MemoryConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        await self.accept()
        await self.channel_layer.group_add('memory_group', self.channel_name)
    
    async def disconnect(self, close_code):
        await self.channel_layer.group_discard('memory_group', self.channel_name)
    
    async def send_memory(self, event):
        response_data = {
            'program_memory_gb': event['app_memory_usage'],
            'system_memory_gb': event['system_memory_usage'],
        }
        
        # Include swap memory data if available
        if event.get('has_swap', False):
            response_data['swap_memory_gb'] = event['swap_memory_usage']
            response_data['has_swap'] = True
        else:
            response_data['has_swap'] = False
            
        await self.send(text_data=json.dumps(response_data))
        
